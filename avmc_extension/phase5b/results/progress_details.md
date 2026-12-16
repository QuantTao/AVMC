## Details

- Seed manifest: `seed_manifest.json`, sha256 `3c752f57c63e75f6e634088c687bf8f538cda3352d3251e432a19d4f35b260f8`
- Candidates in order: [3047731, 1872952, 3720845, 3997256, 4194185, 692282, 2324013, 917492]
- Screening: 2 seeds, 8 cases tested; seed yield 2/2, case yield 8/8; stop: two seeds qualified; qualified seeds [3047731, 1872952]

| seed | F2-A | F2-B | F3-A | F3-B | seed qualifies |
|---|---|---|---|---|---|
| 3047731 | pass | pass | pass | pass | **yes** |
| 1872952 | pass | pass | pass | pass | **yes** |

| checkpoint | files | restore r1 = r2 | restore = live | exact gap at start (J/site) |
|---|---|---|---|---|
| F2_A_s3047731 | checkpoints/F2_A_s3047731/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | nonfinite (diverged F2 start, as in Phase IV) |
| F2_B_s3047731 | checkpoints/F2_B_s3047731/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | nonfinite (diverged F2 start, as in Phase IV) |
| F3_A_s3047731 | checkpoints/F3_A_s3047731/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | 4.523614773069177 |
| F3_B_s3047731 | checkpoints/F3_B_s3047731/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | 4.1927587233657 |
| F2_A_s1872952 | checkpoints/F2_A_s1872952/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | nonfinite (diverged F2 start, as in Phase IV) |
| F2_B_s1872952 | checkpoints/F2_B_s1872952/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | nonfinite (diverged F2 start, as in Phase IV) |
| F3_A_s1872952 | checkpoints/F3_A_s1872952/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | 4.380745570671245 |
| F3_B_s1872952 | checkpoints/F3_B_s1872952/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | 4.405769180837593 |
