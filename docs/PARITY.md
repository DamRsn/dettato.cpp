# Parity with the PyTorch package

Reference: kobimusic/dettato at c4c52e0, run on the CPU in float32 (`py/dump_refs*.py`). C++: `dettato_parity*` tools
(`docs/TESTING.md`). "CPU f32" = the ggml CPU backend with f32 weights; "Vulkan f16" = the RTX 5060 with f16 weights.

The library follows the package's maths, not the order of its arithmetic: what the networks compute agrees with
PyTorch to float32 rounding, and of the decisions made from it (notes, hits, tracks) a few in a thousand come out the
other way, the ones that sit on a threshold or between two clusters. What the tools allow for each is listed in
`docs/TESTING.md`.

The tools run each stage with the classes the pipeline uses and compare what every step and every network produces
with the reference; they do not look inside a network. Each stage is checked against the package's own flow: a
transcriber pass with 8 s windows every 2 s, and a grouper that runs a transcriber pass of its own. The pipeline runs
the transcriber once, with windows every 4 s, and the grouper reads that pass through a store; `dettato_parity_grouper`
takes the grouper's features from that store and compares them with the reference's (`[features]`), so the per-stage
results below carry over. What the wider step changes is measured end to end, at the bottom of this page; the one pass
differs from the package only on recordings that are off A440 (`docs/BENCHMARK.md`).

## Transcriber (`dettato_parity`)

| | CPU f32 | Vulkan f16 |
|---|---|---|
| HCQT (computed on the CPU) | 1.6e-7 rel L2 | the same |
| one window: the hidden states | 3.0e-7 | 4.1e-4 (Vulkan's matmul/conv round f32 through f16) |
| one window: the six probability maps | 3.7e-7 – 1.5e-6 | 4.4e-4 – 1.0e-3 |
| 30 s: the six probability maps | 3.0e-7 – 1.0e-6 | 4.7e-4 – 1.0e-3 |
| notes, 30 s mix | 744 / 744 identical | 738 / 744 (the rest on a decision threshold) |

## Evidence repairer (`dettato_parity_evidence`)

- Network fed the reference evidence: its input features (computed on the host) 7.6e-7 – 1.1e-6, its four outputs
  (keep, onset shift, duration, insertions) 1.3e-7 – 4.2e-7. The candidates decoded from them are the reference's but
  for 0 – 2 of 13,620 on the 4-min song (an onset correction one bin over, where two box sums are level), and the
  repaired notes are the reference's on the 30 s mix (728/728, 729/729) and 4495 and 4497 of 4497 on the 4-min song.
- The evidence assembled from the reference's vectors: the map numbers the same, of the int8 values 0 – 3 in 3.3 million
  one step away (the vectors are standardised in double here, in float32 there).
- Full chain (C++ transcriber -> sink -> repair), CPU f32: 30 s mix 729/729 identical to the reference's f32-accumulation
  variant; 4-min song 4493/4497. The 4: Python's mean is a difference of float32 prefix sums reaching ~2e5 (one step
  1.6e-2); the transcriber's ~1e-7 differences flip those roundings (every evidence difference is within that bound;
  one insertion scores 0.6000 vs Python's 0.6002 at the 0.6 threshold).
- Python's own float16 accumulation of the hidden tap vs its float32 variant: 723/728 and 4479/4497 identical.
- Memory: the sink keeps H only where a note's first frame can fall and prefix sums where its first or last frame can
  (proof from decode.py in `hidden_store.hpp`; 0 misses): 130 MB at its peak on the 4-min song (a 67 MB ring while the
  pass runs, 61 MB of kept vectors) vs 1.55 GB (f32) / 777 MB (f16) for the whole-song tensor Python keeps. (Counted
  by the store itself, before its counters were taken out of the library; the tool no longer prints it.)
- Vulkan f16, full chain, 4-min song: 3599 notes exact, 765 within 1 ms, 132 within 30 ms, 2 unmatched.

## Grouper (`dettato_parity_grouper`)

- CPU f32: tuning within 2e-7 cents; one window's front end, the readers' inputs and the network's outputs at most
  1.9e-6; the predictions over the song 6e-7 – 2.1e-5.
- The per-note features taken from the store: `meta` 1.5e-8 – 3.1e-8. The taps are averaged in float32 here and in
  float16 in the package, so their scales (`fsc`) differ by 4.2e-4 – 4.3e-4 and 0.5 % of the int8 taps are one step
  away (none further).
- The decode on the reference's predictions gives the reference's tracks on the two 30 s fixtures, in all four
  variants of each. On the 4-min song it does in one variant, and in the other three 1 – 3 of the 4,503 notes land in
  another track.
- Past 600 tracklets (recordings of more than about 8 minutes: 297 in the 4-min song, 1,084 in 15 minutes, 2,214 in
  30) only the 600 largest start out able to merge, and which of several equally large ones is among them is the
  sort's choice: numpy's order in the package, the standard library's stable order here. The ones at that edge are
  small (3 notes each at 15 minutes, 8 at 30). Turning the order of equal sizes around puts 58 other tracklets among
  the 600 at 15 minutes and leaves the output of the 15- and the 30-minute recording the same byte for byte.
- End to end from the reference's audio, against the reference *with an exact PCEN*: ARI 0.968 (30 s mix), 1.000 (a
  30-cent-sharp copy that retunes), 0.998 (4-min song), same instruments. Against the package itself: ARI 0.990,
  1.000, 0.987. The gap between the two references is the package's PCEN, which convolves with a float32 FFT whose
  round-off swamps the 200-tap convolution next to silence (4.7e-2 rel L2 on a padded window) and depends on the FFT
  backend (running only the PCEN on CUDA's FFT moves Python's own mix to ARI 0.91). The C++ computes the convolution
  exactly.
- Vulkan f16 end to end: ARI 0.964 / 0.997 / 0.946 vs the exact-PCEN reference. On the 4-min song one tracklet of about
  60 notes sits on a decision of the decode and goes to other tracks; with the reference's features in place of the
  store's the same run gives 0.999.
- Resampler (our soxr stand-in, 0.14 % rel L2 on a retune): identical track assignment on the retuned fixture.

## Drums (`dettato_parity_drums`)

- CPU f32, five fixtures (30 s, 87 s, 4 min, a 30 s pop clip that routes to drum-kit, 0.26 s), given Python's 16 kHz
  signal: the features as the networks read them, rounded through float16, the same but for 0.04 – 0.09 % of the values
  that are one float16 step away (6e-6 – 1.5e-5 rel L2); the five probability maps 8e-8 – 6.9e-6; the router within
  2e-6; the hits identical except, on three of the fixtures, one velocity that rounds the other way at the 3rd decimal
  (the reference value sits on the rounding boundary).
- Vulkan f16: the probability maps 9e-5 – 9.3e-3 (the largest on the timpani map of the 4-min song, after two
  12,000-step GRU layers); 99.4 – 100 % of the hits in common (the same drum at the same onset).
- With our resampler instead of soxr, which is `transcribe()` as shipped: 98.3 – 100 % of the hits in common; of those,
  30 – 60 % have the same velocity to the third decimal.

## End to end (`py/bench/compare_e2e.py`, RTX 5060 with Vulkan and f16 weights vs the package on CUDA)

The pipeline differs from the package's defaults in two ways: one transcriber pass on the retuned audio, and 8 s windows
every 4 s instead of every 2 s. So it is compared with the package twice, as published and with its first pass at the
same 4 s step, and the package's two settings are compared with each other to show how much that step alone moves.
Both recordings are in tune, so the single pass changes nothing here.

4-min song (nine instruments and drums):

| | pitched notes | onset F1 | drum hits | drum F1 | track ARI |
|---|---|---|---|---|---|
| dettato.cpp vs the package at the same 4 s step | 3830 vs 3828 | 0.995 | 971 vs 976 | 0.996 | 0.945 |
| dettato.cpp vs the package as published | 3830 vs 3846 | 0.981 | 971 vs 976 | 0.996 | 0.908 |
| the package at 4 s vs the package as published | 3828 vs 3846 | 0.982 | 976 vs 976 | 1.000 | 0.915 |

30 s of the same song:

| | pitched notes | onset F1 | drum hits | drum F1 | track ARI |
|---|---|---|---|---|---|
| dettato.cpp vs the package at the same 4 s step | 566 vs 566 | 0.995 | 180 vs 177 | 0.992 | 0.969 |
| dettato.cpp vs the package as published | 566 vs 571 | 0.982 | 180 vs 177 | 0.992 | 0.867 |
| the package at 4 s vs the package as published | 566 vs 571 | 0.983 | 177 vs 177 | 1.000 | 0.893 |

Onset F1: same pitch, onsets within 50 ms. Track ARI: the adjusted Rand index of the track assignment over the notes
both runs found.

The notes and drum hits follow the package closely. The tracks are the unstable part, in the package as much as here:
the grouper's decode is a clustering, and a few notes moving changes which clusters merge. On the 4-min song all three
runs write piano, trumpet, trombone, cello, harp, violin, oboe and drums, and split the string and synth notes
differently: dettato.cpp into string ensemble (247 notes) and synth lead (192), the package at 4 s into string ensemble
(335) and synth strings (206), the package as published into synth strings (261) with more of them in the trombone track
(697 notes against 463 and 393). Against the reference instruments of the benchmark recordings the three score the same
(`docs/BENCHMARK.md`).
