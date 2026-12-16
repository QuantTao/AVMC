# AVMC Phase V-B qualification progress

`[##############################] 6/6 stages`

Model calls: 0 (none permitted in this phase). Historical runs untouched.

| stage | status | updated | notes |
|---|---|---|---|
| recover | done | 2026-12-07 22:06:30 EST | recovery_check=F3_A_s2311 11/11 identical; F2_B_s2311 11/11 identical |
| seeds | done | 2026-12-07 22:08:00 EST | manifest_sha256=3c752f57c63e75f6e634088c687bf8f538cda3352d3251e432a19d4f35b260f8; candidates=[3047731, 1872952, 3720845, 3997256, 4194185, 692282, 2324013, 917492]; excluded=44286; used_found=1259 |
| screen | done | 2026-12-07 22:13:03 EST | qualified=[3047731, 1872952]; seed_yield=2/2; case_yield=8/8; stop=two seeds qualified |
| checkpoints | done | 2026-12-07 22:14:32 EST | cases=8; dir=checkpoints/<case>/{init,decision}.npz + episode_meta.json |
| restore_verify | done | 2026-12-07 22:15:59 EST | passed=8/8 |
| report | done | 2026-12-07 22:16:11 EST | csv=qualification_results.csv; rows=8 |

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

