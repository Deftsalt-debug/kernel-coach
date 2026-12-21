export interface Timing {
  ms: number;
  min: number;
  max: number;
  reps: number;
}

export interface Step {
  name: string;
  title: string;
  doc: string;
  lesson: {
    start: string;
    idea: string;
    question: string;
    answer: string;
    code: string;
    prediction: string;
    outcome: string;
  };
  mac?: Timing;
  t4?: Timing;
  lens: { requests: number; conflicts: number; simd: number; occupancy: number };
  sim: {
    cycles: number;
    sm_cycles: number;
    busy_sms: number;
    ipc: number;
    occupancy: number;
    traffic: number;
    l1: number | null;
    l2: number | null;
    conflicts: number;
  };
}

export interface Kernel {
  name: string;
  title: string;
  simSize: string;
  macSize: string;
  t4Size: string | null;
  versions: Step[];
}

export interface Comparison {
  metric: string;
  unit: string;
  lens: number;
  sim: number;
  difference: number;
  agrees: boolean;
  cause: string | null;
}

export interface Snapshot {
  kernels: Kernel[];
  sources: { lens: string; sim: string; metal: string; t4: string | null };
  agreement: {
    threshold: number;
    causes: Record<string, string>;
    kernels: Record<string, Record<string, Comparison[]>>;
  };
  roofline: {
    roofs: {
      name: string;
      tag: 'MODELED' | 'MEASURED';
      source: string;
      gflops: number;
      gbytes_per_s: number;
    }[];
    points: { machine: string; kernel: string; version: string; intensity: number; gflops: number }[];
  };
}

export interface Metric {
  comparison?: 'percentage-points';
  device?: 'mac' | 't4';
  name: string;
  group: 'Measured' | 'Simulated' | 'Modeled';
  read: (row: Step) => number | null | undefined;
  format: (x: number) => string;
  note: string;
}

// The offline document inlines the three classic scripts without a module loader.
declare global {
  interface Window {
    illustration: (kernel: string) => string;
    showAnalysis: () => void;
    showRoofline: () => void;
  }
}
