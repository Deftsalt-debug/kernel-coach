// Runs every .cu version on the CPU shim and checks it against the double-precision reference.
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE
#include <ucontext.h>

#include "harness.h"

namespace kc {
std::vector<Entry>& registry() { static std::vector<Entry> r; return r; }
}  // namespace kc

namespace shim {
Lane* lane = nullptr;
dim3 grid_dim, block_dim;
bool descending = false;

namespace {
enum class State { Ready, AtBlockBarrier, AtShuffle, Done };
constexpr size_t kStack = 64 * 1024;

struct Fiber {
    Lane id;
    State state = State::Ready;
    uint32_t sent = 0;
    ucontext_t ctx;
    std::vector<char> stack = std::vector<char>(kStack);
};

std::vector<Fiber> fibers;
ucontext_t scheduler;
int current = 0;
const std::function<void()>* kernel_body = nullptr;

void entry() {
    (*kernel_body)();
    fibers[current].state = State::Done;  // returning switches to uc_link, the scheduler
}

void suspend(State why) {
    Fiber& f = fibers[current];
    f.state = why;
    swapcontext(&f.ctx, &scheduler);
}

[[noreturn]] void deadlock() {
    std::fprintf(stderr, "deadlock: some lanes reached a barrier or shuffle that others skipped\n");
    std::exit(3);
}

void run_block(int threads) {
    for (int t = 0; t < threads; ++t) {
        Fiber& f = fibers[t];
        f.state = State::Ready;
        getcontext(&f.ctx);
        f.ctx.uc_stack.ss_sp = f.stack.data();
        f.ctx.uc_stack.ss_size = kStack;
        f.ctx.uc_link = &scheduler;
        makecontext(&f.ctx, entry, 0);
    }
    for (;;) {
        for (int k = 0; k < threads; ++k) {
            const int t = descending ? threads - 1 - k : k;
            if (fibers[t].state != State::Ready) continue;
            current = t;
            lane = &fibers[t].id;
            swapcontext(&scheduler, &fibers[t].ctx);
        }
        // Release any warp whose lanes have all arrived at a shuffle.
        bool progress = false;
        int done = 0, at_barrier = 0;
        for (int w = 0; w < threads; w += 32) {
            const int end = std::min(w + 32, threads);
            int waiting = 0;
            for (int t = w; t < end; ++t) waiting += fibers[t].state == State::AtShuffle;
            if (waiting == 32) {
                for (int t = w; t < end; ++t) fibers[t].state = State::Ready;
                progress = true;
            } else if (waiting) {
                deadlock();  // kernels here only shuffle with a full mask
            }
        }
        for (int t = 0; t < threads; ++t) {
            done += fibers[t].state == State::Done;
            at_barrier += fibers[t].state == State::AtBlockBarrier;
        }
        if (done == threads) return;
        if (at_barrier == threads) {
            for (int t = 0; t < threads; ++t) fibers[t].state = State::Ready;
            progress = true;
        }
        if (!progress) deadlock();
    }
}
}  // namespace

int lane_id() { return current % 32; }
void block_barrier() { suspend(State::AtBlockBarrier); }

uint32_t shuffle(uint32_t bits, int source_lane) {
    const int warp_start = current / 32 * 32;
    fibers[current].sent = bits;
    suspend(State::AtShuffle);
    const uint32_t got = fibers[warp_start + source_lane].sent;
    // A second rendezvous, so nobody overwrites `sent` before every lane has read it.
    suspend(State::AtShuffle);
    return got;
}

void launch(dim3 grid, dim3 block, const std::function<void()>& body) {
    grid_dim = grid;
    block_dim = block;
    kernel_body = &body;
    const int threads = block.x * block.y * block.z;
    if (int(fibers.size()) < threads) fibers.resize(threads);
    for (int t = 0; t < threads; ++t)
        fibers[t].id.thread = dim3(t % block.x, t / block.x % block.y, t / (block.x * block.y));
    for (int b = 0; b < grid.x * grid.y * grid.z; ++b) {
        for (int t = 0; t < threads; ++t)
            fibers[t].id.block = dim3(b % grid.x, b / grid.x % grid.y, b / (grid.x * grid.y));
        run_block(threads);
    }
}
}  // namespace shim

// Sizes include the simulator's size, plus awkward ones where the kernel has to handle a remainder.
static std::vector<int> sizes_for(const std::string& kernel) {
    if (kernel == "reduction" || kernel == "histogram") return {1, 255, 4097, 65536};
    if (kernel == "transpose") return {32, 96, 256};
    if (kernel == "softmax") return {8, 128};
    return {64, 128};  // sgemm
}

// The checker itself must reject wrong answers, or every PASS below is meaningless.
static int self_test() {
    int failures = 0;
    auto require = [&](bool cond, const char* what) {
        if (!cond) { std::printf("FAIL self-test: %s\n", what); ++failures; }
    };
    kc::Check a; a.expect(1.0, 1.0, 0.0, 0); require(a.ok, "exact match passes with zero tolerance");
    kc::Check b; b.expect(1.0, 1.1, 0.01, 0); require(!b.ok, "error above tolerance fails");
    kc::Check c; c.expect(NAN, 1.0, 1.0, 0); require(!c.ok, "NaN fails");
    kc::Check d; d.expect(1.0, 1.005, 0.01, 0); require(d.ok && d.worst > 0.49 && d.worst < 0.51, "ratio is error/tolerance");
    require(kc::median({3, 1, 2}) == 2 && kc::median({4, 1, 2, 3}) == 2.5, "median");
    return failures;
}

int main() {
    int failures = self_test(), runs = 0;
    for (const auto& e : kc::registry()) {
        const int before = failures;
        for (int size : sizes_for(e.kernel)) {
            for (bool desc : {false, true}) {
                shim::descending = desc;
                kc::Options o;
                o.size = size; o.reps = 1; o.warmup = 0;
                const int rc = e.run(o);
                failures += rc != 0;
                ++runs;
                if (rc) std::printf("FAIL %s/%s size=%d %s\n", e.kernel.c_str(), e.version.c_str(), size, desc ? "descending" : "ascending");
#ifdef KC_MUTANT
                // The negative test needs one counterexample. The normal runner checks every size and order.
                if (rc) return 1;
#endif
            }
        }
        if (failures == before) std::printf("ok   %s/%s\n", e.kernel.c_str(), e.version.c_str());
    }
    std::printf("%zu versions, %d runs, %d failures\n", kc::registry().size(), runs, failures);
    return failures || kc::registry().empty() ? 1 : 0;
}
