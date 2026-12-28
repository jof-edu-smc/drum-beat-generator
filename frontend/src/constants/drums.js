export const GENRES = [
  "All"
  // "Electronic",
  // "Hip Hop",
  // "Rock",
];

const DEFAULT_ENVELOPE = {
  attack: 0.001,
  decay: 0.15,
  sustain: 0.25,
  release: 0.2
};

export const PRESET_DRUMS = {
  "C2": {
    url: "audio/kick.flac",
    envelope: { attack: 0.001, decay: 0.2, sustain: 0.35, release: 0.25 }
  },
  "C#2": {
    url: "audio/snare_head.flac",
    envelope: { attack: 0.001, decay: 0.12, sustain: 0.2, release: 0.18 }
  },
  "D2": {
    url: "audio/snare_rim.flac",
    envelope: { attack: 0.001, decay: 0.08, sustain: 0.15, release: 0.12 }
  },
  "D#2": {
    url: "audio/snare_x_stick.flac",
    envelope: { attack: 0.001, decay: 0.1, sustain: 0.18, release: 0.15 }
  },
  "E2": {
    url: "audio/tom_1_rim.flac",
    envelope: { attack: 0.001, decay: 0.3, sustain: 0.3, release: 0.3 }
  },
  "F2": {
    url: "audio/tom_1.flac",
    envelope: { attack: 0.001, decay: 0.45, sustain: 0.35, release: 0.4 }
  },
  "F#2": {
    url: "audio/tom_2.flac",
    envelope: { attack: 0.001, decay: 0.4, sustain: 0.3, release: 0.35 }
  },
  "G2": {
    url: "audio/tom_2_rim.flac",
    envelope: { attack: 0.001, decay: 0.2, sustain: 0.25, release: 0.2 }
  },
  "G#2": {
    url: "audio/tom_3.flac",
    envelope: { attack: 0.001, decay: 0.55, sustain: 0.35, release: 0.45 }
  },
  "A2": {
    url: "audio/tom_3_rim.flac",
    envelope: { attack: 0.001, decay: 0.2, sustain: 0.25, release: 0.2 }
  },
  "A#2": {
    url: "audio/hh_open_edge.flac",
    envelope: { attack: 0.001, decay: 0.4, sustain: 0.15, release: 0.35 }
  },
  "B2": {
    url: "audio/hh_open_bow.flac",
    envelope: { attack: 0.001, decay: 0.45, sustain: 0.15, release: 0.4 }
  },
  "C3": {
    url: "audio/hh_closed_bow.flac",
    envelope: { ...DEFAULT_ENVELOPE, decay: 0.08, sustain: 0.05, release: 0.08 }
  },
  "C#3": {
    url: "audio/hh_closed_edge.flac",
    envelope: { ...DEFAULT_ENVELOPE, decay: 0.06, sustain: 0.04, release: 0.06 }
  },
  "D3": {
    url: "audio/hh_pedal.flac",
    envelope: { ...DEFAULT_ENVELOPE, decay: 0.12, sustain: 0.08, release: 0.1 }
  },
  "D#3": {
    url: "audio/crash_1_edge.flac",
    envelope: { attack: 0.001, decay: 0.8, sustain: 0.25, release: 0.8 }
  },
  "E3": {
    url: "audio/crash_1_bow.flac",
    envelope: { attack: 0.001, decay: 0.9, sustain: 0.3, release: 0.9 }
  },
  "F3": {
    url: "audio/crash_2_edge.flac",
    envelope: { attack: 0.001, decay: 0.8, sustain: 0.25, release: 0.8 }
  },
  "F#3": {
    url: "audio/crash_2_bow.flac",
    envelope: { attack: 0.001, decay: 0.9, sustain: 0.3, release: 0.9 }
  },
  "G3": {
    url: "audio/ride_edge.flac",
    envelope: { attack: 0.001, decay: 0.7, sustain: 0.35, release: 0.65 }
  },
  "G#3": {
    url: "audio/ride_bow.flac",
    envelope: { attack: 0.001, decay: 0.8, sustain: 0.4, release: 0.7 }
  },
  "A3": {
    url: "audio/ride_bell.flac",
    envelope: { attack: 0.001, decay: 0.6, sustain: 0.35, release: 0.55 }
  }
};

// Derive DRUM_SAMPLES directly from PRESET_DRUMS to prevent path duplication bugs
export const DRUM_SAMPLES = Object.fromEntries(
  Object.entries(PRESET_DRUMS).map(([note, preset]) => [note, preset.url])
);

export const DRUM_INSTRUMENTS = {
  C2: 'Kick',
  "C#2": 'Snare Head',
  "D2": 'Snare Rim',
  "D#2": 'Snare X-Stick',
  "E2": 'Tom 1 Rim',
  "F2": 'Tom 1',
  "F#2": 'Tom 2',
  "G2": 'Tom 2 Rim',
  "G#2": 'Tom 3',
  "A2": 'Tom 3 Rim',
  "A#2": 'Hi-Hat Open Edge',
  "B2": 'Hi-Hat Open Bow',
  "C3": 'Hi-Hat Closed Bow',
  "C#3": 'Hi-Hat Closed Edge',
  "D3": 'Hi-Hat Pedal',
  "D#3": 'Crash 1 Edge',
  "E3": 'Crash 1 Bow',
  "F3": 'Crash 2 Edge',
  "F#3": 'Crash 2 Bow',
  "G3": 'Ride Edge',
  "G#3": 'Ride Bow',
  "A3": 'Ride Bell'
};

export const DRUM_LANES = Object.keys(PRESET_DRUMS).map((name) => {
  const [, pitch, octave] = name.match(/^([A-G]#?)(\d)$/);
  const midi = (Number(octave) + 1) * 12 + {
    C: 0,
    "C#": 1,
    D: 2,
    "D#": 3,
    E: 4,
    F: 5,
    "F#": 6,
    G: 7,
    "G#": 8,
    A: 9,
    "A#": 10,
    B: 11
  }[pitch];

  return {
    name,
    instrument: DRUM_INSTRUMENTS[name],
    midi,
    sample: DRUM_SAMPLES[name]
  };
});