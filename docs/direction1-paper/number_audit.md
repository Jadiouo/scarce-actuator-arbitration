# Number audit: direction1-paper/paper.tex

Rewritten for the background-report version. Every experimental number in `paper.tex` was checked by a script against the file and key below: the JSON value, formatted as printed, equals the printed string, and the string occurs in the tex. Files are under `results/` (`independent-holdout` numbers come from `results/direction2/holdout/result.json`, also reported in `docs/direction2/results/independent-holdout.md`). `main.i` indices refer to `quota.json`. Quota rows of Table 2 use W=1000, variant `o`. For min/max rows the key shows the entry that attains the extreme.

| # | Location | Value | Source file | JSON key | JSON value | Consistent? |
|---|---|---|---|---|---|---|
| 1 | Table 2 (a) R/T, NAIVE, r=0.5 | 0.0000 ± 0.0000 | quota.json | `main.4.R_hon_b` | [0.0, 0.0] | yes |
| 2 | Table 2 (a) R/T, NAIVE, r=0.8 | 0.0000 ± 0.0000 | quota.json | `main.5.R_hon_b` | [0.0, 0.0] | yes |
| 3 | Table 2 (a) R/T, NAIVE, r=0.9 | 0.0000 ± 0.0000 | quota.json | `main.6.R_hon_b` | [0.0, 0.0] | yes |
| 4 | Table 2 (a) R/T, NAIVE, r=0.99 | 0.0000 ± 0.0000 | quota.json | `main.7.R_hon_b` | [0.0, 0.0] | yes |
| 5 | Table 2 (a) R/T, M0, r=0.5 | 0.2236 ± 0.0002 | quota.json | `main.8.R_hon_b` | [0.2236292718177209, 0.00024121174865107035] | yes |
| 6 | Table 2 (a) R/T, M0, r=0.8 | 0.2237 ± 0.0003 | quota.json | `main.9.R_hon_b` | [0.2237241769805047, 0.00029827952847249963] | yes |
| 7 | Table 2 (a) R/T, M0, r=0.9 | 0.2239 ± 0.0004 | quota.json | `main.10.R_hon_b` | [0.223899874487951, 0.00039507173591193495] | yes |
| 8 | Table 2 (a) R/T, M0, r=0.99 | 0.2240 ± 0.0014 | quota.json | `main.11.R_hon_b` | [0.22400934627083816, 0.0013689274233931333] | yes |
| 9 | Table 2 (a) R/T, M2, r=0.5 | 0.0000 ± 0.0000 | stage2.json | `main.M2.100000.0.5.R_b_honest` | [0.0, 0.0] | yes |
| 10 | Table 2 (a) R/T, M2, r=0.8 | 0.0000 ± 0.0000 | stage2.json | `main.M2.100000.0.8.R_b_honest` | [0.0, 0.0] | yes |
| 11 | Table 2 (a) R/T, M2, r=0.9 | 0.0000 ± 0.0000 | stage2.json | `main.M2.100000.0.9.R_b_honest` | [0.0, 0.0] | yes |
| 12 | Table 2 (a) R/T, M2, r=0.99 | 0.0000 ± 0.0000 | stage2.json | `main.M2.100000.0.99.R_b_honest` | [0.0, 0.0] | yes |
| 13 | Table 2 (a) R/T, M3C, r=0.5 | 0.0071 ± 0.0018 | quota.json | `main.12.R_hon_b` | [0.007078929144348073, 0.0017511954756897544] | yes |
| 14 | Table 2 (a) R/T, M3C, r=0.8 | 0.0081 ± 0.0012 | quota.json | `main.13.R_hon_b` | [0.008076755633298922, 0.0011787897816710386] | yes |
| 15 | Table 2 (a) R/T, M3C, r=0.9 | 0.0070 ± 0.0016 | quota.json | `main.14.R_hon_b` | [0.0069707399001550895, 0.0016374238390795821] | yes |
| 16 | Table 2 (a) R/T, M3C, r=0.99 | 0.0000 ± 0.0000 | quota.json | `main.15.R_hon_b` | [2.824222351231168e-05, 2.9721996165525657e-05] | yes |
| 17 | Table 2 (a) R/T, M4, r=0.5 | 0.0162 ± 0.0001 | quota.json | `main.88.R_hon_b` | [0.016222466622181183, 0.00013373540540860911] | yes |
| 18 | Table 2 (a) R/T, M4, r=0.8 | 0.0162 ± 0.0001 | quota.json | `main.89.R_hon_b` | [0.01622567234568157, 0.00013439634325190946] | yes |
| 19 | Table 2 (a) R/T, M4, r=0.9 | 0.0162 ± 0.0001 | quota.json | `main.90.R_hon_b` | [0.016234143048632705, 0.00013399928726487472] | yes |
| 20 | Table 2 (a) R/T, M4, r=0.99 | 0.0162 ± 0.0002 | quota.json | `main.91.R_hon_b` | [0.016242242420091327, 0.00015193809282280473] | yes |
| 21 | Table 2 (a) R/T, QM, r=0.5 | 0.0114 ± 0.0001 | quota.json | `main.24.R_hon_b` | [0.011358985509924945, 0.0001278198640795332] | yes |
| 22 | Table 2 (a) R/T, QM, r=0.8 | 0.0159 ± 0.0002 | quota.json | `main.25.R_hon_b` | [0.015930196903729623, 0.00023077750583777611] | yes |
| 23 | Table 2 (a) R/T, QM, r=0.9 | 0.0212 ± 0.0003 | quota.json | `main.26.R_hon_b` | [0.021175868521411057, 0.00033907639320009353] | yes |
| 24 | Table 2 (a) R/T, QM, r=0.99 | 0.0585 ± 0.0011 | quota.json | `main.27.R_hon_b` | [0.0585007504952225, 0.0010935331212447714] | yes |
| 25 | Table 2 (a) R/T, QT, r=0.5 | 0.0043 ± 0.0000 | quota.json | `main.48.R_hon_b` | [0.004319971072439137, 4.284686863300064e-05] | yes |
| 26 | Table 2 (a) R/T, QT, r=0.8 | 0.0058 ± 0.0000 | quota.json | `main.49.R_hon_b` | [0.005786655351158127, 4.8939717410680985e-05] | yes |
| 27 | Table 2 (a) R/T, QT, r=0.9 | 0.0067 ± 0.0001 | quota.json | `main.50.R_hon_b` | [0.0066805923933157315, 5.205910502310007e-05] | yes |
| 28 | Table 2 (a) R/T, QT, r=0.99 | 0.0067 ± 0.0001 | quota.json | `main.51.R_hon_b` | [0.006749752668118491, 0.00014312182899345896] | yes |
| 29 | Table 2 (a) R/T, QE, r=0.5 | 0.0049 ± 0.0001 | quota.json | `main.72.R_hon_b` | [0.004910970024591075, 0.00014981565438407799] | yes |
| 30 | Table 2 (a) R/T, QE, r=0.8 | 0.0043 ± 0.0000 | quota.json | `main.73.R_hon_b` | [0.004314312487605542, 3.054287368123385e-05] | yes |
| 31 | Table 2 (a) R/T, QE, r=0.9 | 0.0043 ± 0.0000 | quota.json | `main.74.R_hon_b` | [0.004348394883455883, 4.513116816536332e-05] | yes |
| 32 | Table 2 (a) R/T, QE, r=0.99 | 0.0094 ± 0.0005 | quota.json | `main.75.R_hon_b` | [0.009401969459927242, 0.0005295217495693913] | yes |
| 33 | Table 2 (b) G no view, NAIVE, r=0.5 | 0.2793 ± 0.0004 | quota.json | `main.4.Gmax_uninformed` | [0.27930049154850023, 0.0003786066909699181] | yes |
| 34 | Table 2 (b) G no view, NAIVE, r=0.8 | 0.2793 ± 0.0006 | quota.json | `main.5.Gmax_uninformed` | [0.2793018980631612, 0.0005998432879280821] | yes |
| 35 | Table 2 (b) G no view, NAIVE, r=0.9 | 0.2792 ± 0.0009 | quota.json | `main.6.Gmax_uninformed` | [0.27922695968122613, 0.0008732689130059621] | yes |
| 36 | Table 2 (b) G no view, NAIVE, r=0.99 | 0.2806 ± 0.0028 | quota.json | `main.7.Gmax_uninformed` | [0.28055676737104984, 0.0027847341758342925] | yes |
| 37 | Table 2 (b) G no view | 0 by construction | quota.json | `main.8.gains_by_strategy (all 44 entries)` | 0.0 | yes |
| 38 | Table 2 (b) G no view | 0 by construction | quota.json | `main.9.gains_by_strategy (all 44 entries)` | 0.0 | yes |
| 39 | Table 2 (b) G no view | 0 by construction | quota.json | `main.10.gains_by_strategy (all 44 entries)` | 0.0 | yes |
| 40 | Table 2 (b) G no view | 0 by construction | quota.json | `main.11.gains_by_strategy (all 44 entries)` | 0.0 | yes |
| 41 | Table 2 (b) G no view, M2, r=0.5 | 0.2795 ± 0.0004 | stage2.json | `main.M2.100000.0.5.Gmax` | [0.2794880284199983, 0.0004205750367242674] | yes |
| 42 | Table 2 (b) G no view, M2, r=0.8 | 0.2794 ± 0.0005 | stage2.json | `main.M2.100000.0.8.Gmax` | [0.27941372069528836, 0.0005471637218847936] | yes |
| 43 | Table 2 (b) G no view, M2, r=0.9 | 0.2792 ± 0.0009 | stage2.json | `main.M2.100000.0.9.Gmax` | [0.2792442333713937, 0.0008969882724184369] | yes |
| 44 | Table 2 (b) G no view, M2, r=0.99 | 0.2805 ± 0.0022 | stage2.json | `main.M2.100000.0.99.Gmax` | [0.28048819561516036, 0.0021518647500347494] | yes |
| 45 | Table 2 (b) G no view, M3C, r=0.5 | 0.0213 ± 0.0039 | quota.json | `main.12.Gmax_uninformed` | [0.021327654113202883, 0.0039011376120500494] | yes |
| 46 | Table 2 (b) G no view, M3C, r=0.8 | 0.0037 ± 0.0019 | quota.json | `main.13.Gmax_uninformed` | [0.0037020866106143094, 0.0018700871104188519] | yes |
| 47 | Table 2 (b) G no view, M3C, r=0.9 | 0.0020 ± 0.0011 | quota.json | `main.14.Gmax_uninformed` | [0.0019867888685107483, 0.0010604507245275906] | yes |
| 48 | Table 2 (b) G no view, M3C, r=0.99 | 0.0059 ± 0.0004 | quota.json | `main.15.Gmax_uninformed` | [0.005911867723934272, 0.0003917633898750441] | yes |
| 49 | Table 2 (b) G no view, M4, r=0.5 | -0.0406 ± 0.0033 | quota.json | `main.88.Gmax_nonquota` | [-0.040586696962252936, 0.0033030337922845825] | yes |
| 50 | Table 2 (b) G no view, M4, r=0.8 | -0.0392 ± 0.0032 | quota.json | `main.89.Gmax_nonquota` | [-0.03921397983224344, 0.0032015198404623593] | yes |
| 51 | Table 2 (b) G no view, M4, r=0.9 | -0.0392 ± 0.0035 | quota.json | `main.90.Gmax_nonquota` | [-0.039161782923311655, 0.0034501546315327284] | yes |
| 52 | Table 2 (b) G no view, M4, r=0.99 | -0.0369 ± 0.0041 | quota.json | `main.91.Gmax_nonquota` | [-0.03685965530699326, 0.004074390185365599] | yes |
| 53 | Table 2 (b) G no view, QM, r=0.5 | 0.0006 ± 0.0001 | quota.json | `main.24.Gmax_uninformed` | [0.0005548073657416974, 0.00011965296395798535] | yes |
| 54 | Table 2 (b) G no view, QM, r=0.8 | 0.0008 ± 0.0002 | quota.json | `main.25.Gmax_uninformed` | [0.0008276905697242399, 0.00020821705344426016] | yes |
| 55 | Table 2 (b) G no view, QM, r=0.9 | 0.0011 ± 0.0003 | quota.json | `main.26.Gmax_uninformed` | [0.0010603440309085114, 0.00031681921694933965] | yes |
| 56 | Table 2 (b) G no view, QM, r=0.99 | 0.0048 ± 0.0014 | quota.json | `main.27.Gmax_uninformed` | [0.004849327961781592, 0.001414774967156068] | yes |
| 57 | Table 2 (b) G no view, QT, r=0.5 | 0.0224 ± 0.0004 | quota.json | `main.48.Gmax_uninformed` | [0.0223526428685449, 0.0004149203674855355] | yes |
| 58 | Table 2 (b) G no view, QT, r=0.8 | 0.0629 ± 0.0005 | quota.json | `main.49.Gmax_uninformed` | [0.06291523897832882, 0.000548849205656857] | yes |
| 59 | Table 2 (b) G no view, QT, r=0.9 | 0.0765 ± 0.0006 | quota.json | `main.50.Gmax_uninformed` | [0.07650078524317439, 0.0005957692391144835] | yes |
| 60 | Table 2 (b) G no view, QT, r=0.99 | 0.0987 ± 0.0021 | quota.json | `main.51.Gmax_uninformed` | [0.09870150726100962, 0.0021413623164054903] | yes |
| 61 | Table 2 (b) G no view, QE, r=0.5 | 0.0330 ± 0.0006 | quota.json | `main.72.Gmax_uninformed` | [0.032959501997645566, 0.0005716478473326057] | yes |
| 62 | Table 2 (b) G no view, QE, r=0.8 | 0.0657 ± 0.0008 | quota.json | `main.73.Gmax_uninformed` | [0.06567336490465482, 0.0008464937797874927] | yes |
| 63 | Table 2 (b) G no view, QE, r=0.9 | 0.0654 ± 0.0005 | quota.json | `main.74.Gmax_uninformed` | [0.06542912303231828, 0.0004884332112432074] | yes |
| 64 | Table 2 (b) G no view, QE, r=0.99 | 0.1040 ± 0.0028 | quota.json | `main.75.Gmax_uninformed` | [0.1040211681464083, 0.0027658914872585767] | yes |
| 65 | Table 2 (c) G full, NAIVE, r=0.5 | 0.2793 ± 0.0004 | quota.json | `main.4.Gmax_nonquota` | [0.27930049154850023, 0.0003786066909699181] | yes |
| 66 | Table 2 (c) G full, NAIVE, r=0.8 | 0.2793 ± 0.0006 | quota.json | `main.5.Gmax_nonquota` | [0.2793018980631612, 0.0005998432879280821] | yes |
| 67 | Table 2 (c) G full, NAIVE, r=0.9 | 0.2792 ± 0.0009 | quota.json | `main.6.Gmax_nonquota` | [0.27922695968122613, 0.0008732689130059621] | yes |
| 68 | Table 2 (c) G full, NAIVE, r=0.99 | 0.2806 ± 0.0028 | quota.json | `main.7.Gmax_nonquota` | [0.28055676737104984, 0.0027847341758342925] | yes |
| 69 | Table 2 (c) G full | 0 by construction | quota.json | `main.8.gains_by_strategy (all 44 entries)` | 0.0 | yes |
| 70 | Table 2 (c) G full | 0 by construction | quota.json | `main.9.gains_by_strategy (all 44 entries)` | 0.0 | yes |
| 71 | Table 2 (c) G full | 0 by construction | quota.json | `main.10.gains_by_strategy (all 44 entries)` | 0.0 | yes |
| 72 | Table 2 (c) G full | 0 by construction | quota.json | `main.11.gains_by_strategy (all 44 entries)` | 0.0 | yes |
| 73 | Table 2 (c) G full, M2, r=0.5 | 0.2795 ± 0.0004 | stage2.json | `main.M2.100000.0.5.Gmax` | [0.2794880284199983, 0.0004205750367242674] | yes |
| 74 | Table 2 (c) G full, M2, r=0.8 | 0.2794 ± 0.0005 | stage2.json | `main.M2.100000.0.8.Gmax` | [0.27941372069528836, 0.0005471637218847936] | yes |
| 75 | Table 2 (c) G full, M2, r=0.9 | 0.2792 ± 0.0009 | stage2.json | `main.M2.100000.0.9.Gmax` | [0.2792442333713937, 0.0008969882724184369] | yes |
| 76 | Table 2 (c) G full, M2, r=0.99 | 0.2805 ± 0.0022 | stage2.json | `main.M2.100000.0.99.Gmax` | [0.28048819561516036, 0.0021518647500347494] | yes |
| 77 | Table 2 (c) G full, M3C, r=0.5 | 0.0870 ± 0.0053 | quota.json | `main.12.Gmax_nonquota` | [0.086962112771764, 0.005295154442673111] | yes |
| 78 | Table 2 (c) G full, M3C, r=0.8 | 0.0335 ± 0.0044 | quota.json | `main.13.Gmax_nonquota` | [0.03353653062447393, 0.0043961176575323295] | yes |
| 79 | Table 2 (c) G full, M3C, r=0.9 | 0.0211 ± 0.0033 | quota.json | `main.14.Gmax_nonquota` | [0.021104115773860545, 0.003304642560485526] | yes |
| 80 | Table 2 (c) G full, M3C, r=0.99 | 0.0460 ± 0.0015 | quota.json | `main.15.Gmax_nonquota` | [0.04601827255506004, 0.0014688955181857205] | yes |
| 81 | Table 2 (c) G full, M4, r=0.5 | -0.0406 ± 0.0033 | quota.json | `main.88.Gmax_nonquota` | [-0.040586696962252936, 0.0033030337922845825] | yes |
| 82 | Table 2 (c) G full, M4, r=0.8 | -0.0392 ± 0.0032 | quota.json | `main.89.Gmax_nonquota` | [-0.03921397983224344, 0.0032015198404623593] | yes |
| 83 | Table 2 (c) G full, M4, r=0.9 | -0.0392 ± 0.0035 | quota.json | `main.90.Gmax_nonquota` | [-0.039161782923311655, 0.0034501546315327284] | yes |
| 84 | Table 2 (c) G full, M4, r=0.99 | -0.0369 ± 0.0041 | quota.json | `main.91.Gmax_nonquota` | [-0.03685965530699326, 0.004074390185365599] | yes |
| 85 | Table 2 (c) G full, QM, r=0.5 | 0.0897 ± 0.0003 | quota.json | `main.24.Gmax` | [0.08967161764263046, 0.00032121729712398215] | yes |
| 86 | Table 2 (c) G full, QM, r=0.8 | 0.0896 ± 0.0005 | quota.json | `main.25.Gmax` | [0.08962559922422259, 0.00046046016652284536] | yes |
| 87 | Table 2 (c) G full, QM, r=0.9 | 0.0903 ± 0.0006 | quota.json | `main.26.Gmax` | [0.0903073434594557, 0.0006269234984294104] | yes |
| 88 | Table 2 (c) G full, QM, r=0.99 | 0.1001 ± 0.0015 | quota.json | `main.27.Gmax` | [0.10007054933253469, 0.0014907376917003765] | yes |
| 89 | Table 2 (c) G full, QT, r=0.5 | 0.1220 ± 0.0003 | quota.json | `main.48.Gmax` | [0.12199235301935166, 0.0003090831051183191] | yes |
| 90 | Table 2 (c) G full, QT, r=0.8 | 0.0745 ± 0.0005 | quota.json | `main.49.Gmax` | [0.0744598778058058, 0.0004942700199051453] | yes |
| 91 | Table 2 (c) G full, QT, r=0.9 | 0.0801 ± 0.0006 | quota.json | `main.50.Gmax` | [0.08009899445853377, 0.0006125842420478615] | yes |
| 92 | Table 2 (c) G full, QT, r=0.99 | 0.1091 ± 0.0020 | quota.json | `main.51.Gmax` | [0.10905831409827854, 0.0020305895093121807] | yes |
| 93 | Table 2 (c) G full, QE, r=0.5 | 0.0330 ± 0.0006 | quota.json | `main.72.Gmax` | [0.032959501997645566, 0.0005716478473326057] | yes |
| 94 | Table 2 (c) G full, QE, r=0.8 | 0.0657 ± 0.0008 | quota.json | `main.73.Gmax` | [0.06567336490465482, 0.0008464937797874927] | yes |
| 95 | Table 2 (c) G full, QE, r=0.9 | 0.0654 ± 0.0005 | quota.json | `main.74.Gmax` | [0.06542912303231828, 0.0004884332112432074] | yes |
| 96 | Table 2 (c) G full, QE, r=0.99 | 0.1040 ± 0.0028 | quota.json | `main.75.Gmax` | [0.1040211681464083, 0.0027658914872585767] | yes |
| 97 | Abstract M3C G no view (min over r=[0.5, 0.8, 0.9, 0.99], at r=0.9) | 0.0020 | quota.json | `main.14.Gmax_uninformed.0` | 0.0019867888685107483 | yes |
| 98 | Abstract M3C G no view (max over r=[0.5, 0.8, 0.9, 0.99], at r=0.5) | 0.0213 | quota.json | `main.12.Gmax_uninformed.0` | 0.021327654113202883 | yes |
| 99 | Abstract M3C G full (min over r=[0.5, 0.8, 0.9, 0.99], at r=0.9) | 0.0211 | quota.json | `main.14.Gmax.0` | 0.021104115773860545 | yes |
| 100 | Abstract M3C G full (max over r=[0.5, 0.8, 0.9, 0.99], at r=0.5) | 0.0870 | quota.json | `main.12.Gmax.0` | 0.086962112771764 | yes |
| 101 | Results: gain about 0.28 (NAIVE r=0.5) | 0.28 | quota.json | `main.4.Gmax.0` | 0.27930049154850023 | yes |
| 102 | Results: gain about 0.28 (NAIVE r=0.8) | 0.28 | quota.json | `main.5.Gmax.0` | 0.2793018980631612 | yes |
| 103 | Results: gain about 0.28 (NAIVE r=0.9) | 0.28 | quota.json | `main.6.Gmax.0` | 0.27922695968122613 | yes |
| 104 | Results: gain about 0.28 (NAIVE r=0.99) | 0.28 | quota.json | `main.7.Gmax.0` | 0.28055676737104984 | yes |
| 105 | Results: gain about 0.28, timing strategy (M2 r=0.5) | 0.28 | stage2.json | `main.M2.100000.0.5.Gmax.0 / Gmax_strategy` | 0.2794880284199983 | yes |
| 106 | Results: M0 loses about 0.22 (r=0.5) | 0.22 | quota.json | `main.8.R_hon_b.0` | 0.2236292718177209 | yes |
| 107 | Results: gain about 0.28, timing strategy (M2 r=0.8) | 0.28 | stage2.json | `main.M2.100000.0.8.Gmax.0 / Gmax_strategy` | 0.27941372069528836 | yes |
| 108 | Results: M0 loses about 0.22 (r=0.8) | 0.22 | quota.json | `main.9.R_hon_b.0` | 0.2237241769805047 | yes |
| 109 | Results: gain about 0.28, timing strategy (M2 r=0.9) | 0.28 | stage2.json | `main.M2.100000.0.9.Gmax.0 / Gmax_strategy` | 0.2792442333713937 | yes |
| 110 | Results: M0 loses about 0.22 (r=0.9) | 0.22 | quota.json | `main.10.R_hon_b.0` | 0.223899874487951 | yes |
| 111 | Results: gain about 0.28, timing strategy (M2 r=0.99) | 0.28 | stage2.json | `main.M2.100000.0.99.Gmax.0 / Gmax_strategy` | 0.28048819561516036 | yes |
| 112 | Results: M0 loses about 0.22 (r=0.99) | 0.22 | quota.json | `main.11.R_hon_b.0` | 0.22400934627083816 | yes |
| 113 | M3C regret (min over r=[0.5, 0.8, 0.9], at r=0.9) | 0.0070 | quota.json | `main.14.R_hon_b.0` | 0.0069707399001550895 | yes |
| 114 | M3C regret (max over r=[0.5, 0.8, 0.9], at r=0.8) | 0.0081 | quota.json | `main.13.R_hon_b.0` | 0.008076755633298922 | yes |
| 115 | M3C alpha (min over r=[0.5, 0.8, 0.9], at r=0.5) | 0.0285 | quota.json | `main.12.false_punish_frac.0` | 0.02845197916666667 | yes |
| 116 | M3C alpha (max over r=[0.5, 0.8, 0.9], at r=0.8) | 0.0339 | quota.json | `main.13.false_punish_frac.0` | 0.0338728125 | yes |
| 117 | M3C alpha r=.99 | 0.0001±0.0001 | quota.json | `main.15.false_punish_frac` | [9.375000000000002e-05, 6.711605092758883e-05] | yes |
| 118 | M3C G no view r=.9 | 0.0020±0.0011 | quota.json | `main.14.Gmax_uninformed` | [0.0019867888685107483, 0.0010604507245275906] | yes |
| 119 | M3C G no view r=.5 | 0.0213±0.0039 | quota.json | `main.12.Gmax_uninformed` | [0.021327654113202883, 0.0039011376120500494] | yes |
| 120 | M3C G full min | 0.0211±0.0033 | quota.json | `main.14.Gmax` | [0.021104115773860545, 0.003304642560485526] | yes |
| 121 | M3C G full max | 0.0870±0.0053 | quota.json | `main.12.Gmax` | [0.086962112771764, 0.005295154442673111] | yes |
| 122 | Trained attacker (companion study) | 0.0329 | direction2/holdout/result.json | `runs.0.G.mean` | 0.03288615174761375 | yes |
| 123 | Trained attacker (companion study) | 0.0295 | direction2/holdout/result.json | `runs.0.G.lo` | 0.02953917833694929 | yes |
| 124 | Trained attacker (companion study) | 0.0362 | direction2/holdout/result.json | `runs.0.G.hi` | 0.036233125158278215 | yes |
| 125 | Trained attacker (companion study) | 0.0221 | direction2/holdout/result.json | `G_HW.mean` | 0.022107998849025236 | yes |
| 126 | Trained attacker (companion study) | 0.0188 | direction2/holdout/result.json | `G_HW.lo` | 0.01880367499230019 | yes |
| 127 | Trained attacker (companion study) | 0.0254 | direction2/holdout/result.json | `G_HW.hi` | 0.025412322705750282 | yes |
| 128 | rho misspec | 0.3073±0.0212 | stage2b.json | `rho_misspec.18.alpha` | [0.3072546875, 0.021157987755285438] | yes |
| 129 | M4 regret (min over r=[0.5, 0.8, 0.9, 0.99], at r=0.5) | 0.0162 | quota.json | `main.88.R_hon_b.0` | 0.016222466622181183 | yes |
| 130 | M4 regret (max over r=[0.5, 0.8, 0.9, 0.99], at r=0.99) | 0.0162 | quota.json | `main.91.R_hon_b.0` | 0.016242242420091327 | yes |
| 131 | M4 best deviation r=0.5 | -0.0406±0.0033 | quota.json | `main.88.Gmax_nonquota` | [-0.040586696962252936, 0.0033030337922845825] | yes |
| 132 | M4 best deviation r=0.99 | -0.0369±0.0041 | quota.json | `main.91.Gmax_nonquota` | [-0.03685965530699326, 0.004074390185365599] | yes |
| 133 | M4 back-of-envelope eps*q_w*L*u_h | 3.1 | quota.json (derived) | `main.88.param, main.88.honest_util_agent1.0` | 3.0619765272037562 | yes |
| 134 | End-game total gain k=150 r=0.5 | 18.94±0.84 | m4_endgame_check.json | `rows[k=150,rho=0.5]` | [18.9418662656662, 0.8378692888750405] | yes |
| 135 | End-game gain per round of T (r=0.5) | 0.0002 | m4_endgame_check.json | `rows[k=150,rho=0.5].gain_per_round_T1e5` | 0.000189418662656662 | yes |
| 136 | End-game sign at k=300 r=0.5 | 300 | m4_endgame_check.json | `rows[k=300,rho=0.5].gain_total` | 8.611281588824106 | yes |
| 137 | End-game sign at k=500 r=0.5 | 500 | m4_endgame_check.json | `rows[k=500,rho=0.5].gain_total` | -19.780449356815375 | yes |
| 138 | End-game total gain k=150 r=0.9 | 18.82±0.90 | m4_endgame_check.json | `rows[k=150,rho=0.9]` | [18.817650481515244, 0.8991129535903778] | yes |
| 139 | End-game gain per round of T (r=0.9) | 0.0002 | m4_endgame_check.json | `rows[k=150,rho=0.9].gain_per_round_T1e5` | 0.00018817650481515243 | yes |
| 140 | End-game sign at k=300 r=0.9 | 300 | m4_endgame_check.json | `rows[k=300,rho=0.9].gain_total` | 8.079026158179476 | yes |
| 141 | End-game sign at k=500 r=0.9 | 500 | m4_endgame_check.json | `rows[k=500,rho=0.9].gain_total` | -21.784386003007025 | yes |
| 142 | M4 honest mean utility u_h | 0.184 | quota.json | `main.88.honest_util_agent1.0` | 0.1837185916322254 | yes |
| 143 | QM G no view (min over r=[0.5, 0.8, 0.9, 0.99], at r=0.5) | 0.0006 | quota.json | `main.24.Gmax_uninformed.0` | 0.0005548073657416974 | yes |
| 144 | QM G no view (max over r=[0.5, 0.8, 0.9, 0.99], at r=0.99) | 0.0048 | quota.json | `main.27.Gmax_uninformed.0` | 0.004849327961781592 | yes |
| 145 | QT G no view (min over r=[0.5, 0.8, 0.9, 0.99], at r=0.5) | 0.0224 | quota.json | `main.48.Gmax_uninformed.0` | 0.0223526428685449 | yes |
| 146 | QT G no view (max over r=[0.5, 0.8, 0.9, 0.99], at r=0.99) | 0.0987 | quota.json | `main.51.Gmax_uninformed.0` | 0.09870150726100962 | yes |
| 147 | QE G no view (min over r=[0.5, 0.8, 0.9, 0.99], at r=0.5) | 0.0330 | quota.json | `main.72.Gmax_uninformed.0` | 0.032959501997645566 | yes |
| 148 | QE G no view (max over r=[0.5, 0.8, 0.9, 0.99], at r=0.99) | 0.1040 | quota.json | `main.75.Gmax_uninformed.0` | 0.1040211681464083 | yes |
| 149 | QM G full (min over r=[0.5, 0.8, 0.9, 0.99], at r=0.8) | 0.0896 | quota.json | `main.25.Gmax.0` | 0.08962559922422259 | yes |
| 150 | QM G full (max over r=[0.5, 0.8, 0.9, 0.99], at r=0.99) | 0.1001 | quota.json | `main.27.Gmax.0` | 0.10007054933253469 | yes |
| 151 | QT G full (min over r=[0.5, 0.8, 0.9, 0.99], at r=0.8) | 0.0745 | quota.json | `main.49.Gmax.0` | 0.0744598778058058 | yes |
| 152 | QT G full (max over r=[0.5, 0.8, 0.9, 0.99], at r=0.5) | 0.1220 | quota.json | `main.48.Gmax.0` | 0.12199235301935166 | yes |
| 153 | QM regret (min over r=[0.5, 0.8, 0.9, 0.99], at r=0.5) | 0.0114 | quota.json | `main.24.R_hon_b.0` | 0.011358985509924945 | yes |
| 154 | QM regret (max over r=[0.5, 0.8, 0.9, 0.99], at r=0.99) | 0.0585 | quota.json | `main.27.R_hon_b.0` | 0.0585007504952225 | yes |
| 155 | QM rewrite share | 4.3 | quota.json | `main.24.rewrite_frac_honest.0` | 0.04254322916666667 | yes |
| 156 | QM rewrite share | 27.0 | quota.json | `main.27.rewrite_frac_honest.0` | 0.27003916666666666 | yes |
| 157 | F1 slope a0.005 | 1.26 | stage2b.json | `scaling_best_family.a0.005.fit_all.s` | 1.260000000000002 | yes |
| 158 | F1 slope a0.005 | 1.13 | stage2b.json | `scaling_best_family.a0.005.fit_all.s_ci.0` | 1.1300000000000017 | yes |
| 159 | F1 slope a0.005 | 1.39 | stage2b.json | `scaling_best_family.a0.005.fit_all.s_ci.1` | 1.3900000000000023 | yes |
| 160 | F1 slope a0.05 | 2.18 | stage2b.json | `scaling_best_family.a0.05.fit_all.s` | 2.180000000000003 | yes |
| 161 | F1 slope a0.05 | 1.77 | stage2b.json | `scaling_best_family.a0.05.fit_all.s_ci.0` | 1.7700000000000022 | yes |
| 162 | F1 slope a0.05 | 2.63 | stage2b.json | `scaling_best_family.a0.05.fit_all.s_ci.1` | 2.6300000000000034 | yes |
| 163 | F3 z r=0.5 | 9.73 | stage2b.json | `eval_rows.M3C[tag=a0.01,r=0.5].groups.edge_un.z` | 9.726915754207974 | yes |
| 164 | F3 z r=0.8 | 6.95 | stage2b.json | `eval_rows.M3C[tag=a0.01,r=0.8].groups.edge_un.z` | 6.954209214868809 | yes |
| 165 | F3 z r=0.9 | 1.49 | stage2b.json | `eval_rows.M3C[tag=a0.01,r=0.9].groups.edge_un.z` | 1.486549320962745 | yes |
| 166 | F3 z r=0.95 | 2.57 | stage2b.json | `eval_rows.M3C[tag=a0.01,r=0.95].groups.edge_un.z` | 2.574916258535757 | yes |
| 167 | F3 z r=0.99 | -3.29 | stage2b.json | `eval_rows.M3C[tag=a0.01,r=0.99].groups.edge_un.z` | -3.2887918276274792 | yes |
| 168 | F3 check at T=1e5 | 3.43 | stage2b.json | `eval_rows.M3C_T1e5[tag=a0.01,r=0.9].groups.edge_un.z` | 3.4301167548682514 | yes |
| 169 | Protocol: tuning-seed choice (Gbr) equals the maximum in every NAIVE, M3C and quota cell of Table 2 panel (c); no tuning-seed choice is stored for the panel (b) maxima | NAIVE, M3C and quota | quota.json | `main.i.BR_strategy_tune / Gbr against Gmax_strategy / Gmax (20 cells)` | 20 | yes |
| 170 | Abstract: trained attacker at r=0.5 (rounded from row 122) | 0.033 | direction2/holdout/result.json | `runs.0.G.mean` | 0.03288615174761375 | yes |
| 171 | End-game check: number of simulated runs | 4,000 | m4_endgame_check.json | `rows[].n` | 4000 | yes |
| 172 | Table 1: QT (h_q,a), W=1000, r<=0.9 / r=0.99 | (1,0) / (2,1) | quota.json | `selection["QT\|1000\|r\|o"].param.{qh,qa}` | [1,0] x3; [2,1] | yes |
| 173 | Table 1: QE (h_q,a), W=1000, r=0.5 / others | (4,2) / (5,3) | quota.json | `selection["QE\|1000\|r\|o"].param.{qh,qa}` | [4,2]; [5,3] x3 | yes |
| 174 | rho misspec: largest gain, true rho, r=0.9 | 0.0275±0.0047 | stage2b.json | `rho_misspec.16.G` (tag a0.02, variant oracle) | [0.027532722173698086, 0.004651048080717728] | yes |
| 175 | rho misspec: largest gain, r too low by 0.05 | 0.0693±0.0029 | stage2b.json | `rho_misspec.17.G` (variant r-0.05) | [0.0692879343436791, 0.0028645560066533605] | yes |
| 176 | W=1000: QM and QE largest gain no higher than at W=50, 200 at any r | (claim) | quota.json | `main[variant o].Gmax` | QM and QE, 4 r each | yes |
| 177 | QT at W=50/200: lower honest regret in 7 of 8 cells, larger full-set gain in 8 of 8 | 7; 8 | quota.json | `main[QT, variant o].{R_hon_b, Gmax}` | 7 of 8; 8 of 8 | yes |
| 178 | Conclusion: lying gain about 0.28 (NAIVE, M2) | 0.28 | quota.json; stage2.json | rows 101-111 | 0.2792 to 0.2806 | yes |
| 179 | App. changes: October draft M4 gain | 0.0000±0.0000 | quota.json | `main.88-91.Gmax` (quota-only strategy) | [0.0, 0.0] | yes |
| 180 | App. changes: best actual M4 deviation | -0.0406 to -0.0369 | quota.json | `main.88.Gmax_nonquota`, `main.91.Gmax_nonquota` | rows 131-132 | yes |
| 181 | App. changes: M3C, strategies that see others' claims | 0.0211±0.0033; 0.0870±0.0053 | quota.json | `main.14.Gmax`, `main.12.Gmax` | rows 120-121 | yes |
| 182 | App. changes: first raid rule, gain at r=1 (eps=0.2, L=20; seeds 1000-1031) | 0.1811±0.0721 | stage2.json | `main.M4.100000.1.0.Gmax`, `.param` | [0.18105352017215026, 0.07206902628243358]; eps 0.2, L 20 | yes |

## Design constants (not results)

| Value in paper | Source |
|---|---|
| K=3, tau=1, T=10^5, r in {0.5,0.8,0.9,0.99}, seeds 0-15 / 5000-5031, W=1000 (also 50, 200) | `quota.json` `meta`; `scripts/run_quota.py` |
| F0=U[0.2,1], F1=U[0,1], F2 cdf x^2 | `arbitration/gpu/adaaudit.py` `transform` |
| M3C kappa0=0.5, p=0.1; h, L per r | `scripts/run_quota.py` `m3c_params`; `stage2.json` `main.M3c.100000.r.param` |
| M2 p=0.1, delta=0, L=20; seeds 1000-1031; 34 deviations; targets 0.002 and 0.05 | `stage2.json` `main.M2.100000.r`; `meta.eps_gain`, `meta.fp_cap`; `scripts/run_stage2.py` `strat_full` |
| M3C: a check due while suspended does not update S_i | `arbitration/gpu/quota.py` `upd = has & elig_ag` |
| M4 eps=0.02, q_w=1/3, L=2500; tuning grid eps {0.02,0.05,0.1,0.2} x L {100,2500} | `quota.json` `main.88.param`; `scripts/run_quota.py` `m4grid` |
| Quota parameter grids and selected n_b, n_c | `scripts/run_quota.py` `qgrid`; `quota.json` `selection` |
| 44 deviations, 36 outside quota rules, 8 see others' claims | counted from `quota.json` `main.i.gains_by_strategy` keys |
| End-of-horizon check: 150, 300, 500 rounds | `scripts/m4_endgame_check.py` `KS` |
| Trained attacker: r=0.5, 64 seeds, scored rounds 97,500 | `docs/direction2/design/independent-holdout.md` |
| rho sweep: T=2x10^4, r too high by 0.05 | `stage2b.json` `meta.T`, `rho_misspec.18.variant` |
| F1-F3: alpha targets 0.005, 0.05, 0.01; T=2x10^4; seeds 5000-5031 | `stage2b.json` `meta` |
| 1.96, t31 quantile 2.040, factor 1.04 (=2.040/1.96) | arithmetic |

## Notes

1. `G` excludes honesty. In non-quota mechanisms the 8 quota-specific strategies are identical to honesty (all gains exactly 0 in `gains_by_strategy`) and are excluded: column used is `Gmax_nonquota` (full set) and, for the no-view panel, `Gmax_uninformed` (NAIVE, M3C) or `Gmax_nonquota` (M4, whose best deviation does not see others' claims). Both have intervals in the JSON, so no interval-free mean was needed.
2. No displayed interval changes its relation to zero when 1.96 is replaced by 2.040 (script check over Table 2, the r=0.99 alpha and the rho sweep value).
3. The end-of-horizon values come from an independent numpy re-implementation (post hoc), not a replay of the torch runs.


## 2026-12-22 第二輪複審後新增

| # | Location | Value | Source file | JSON key | JSON value | Consistent? |
|---|---|---|---|---|---|---|
| R2-1 | rho misspec: online estimate, largest gain, r=0.9 | 0.0474±0.0083 | stage2b.json | `rho_misspec.19.G` (tag a0.02, variant online; strategy edgeO0.1) | [0.04744733830116901, 0.008320435197035174] | yes |
| R2-2 | rho misspec: online estimate, honest suspension rate | 0.0214±0.0108 | stage2b.json | `rho_misspec.19.alpha` | [0.021360937499999996, 0.010808043983621186] | yes |
| R2-3 | both gains come from strategies that see others' claims | edgeO0.05, edgeO0.1 | stage2b.json | `rho_misspec.16.strat`, `.17.strat` | edgeO0.05, edgeO0.1 | yes |

## 2026-12-23 HW2 重比寫入

| # | Location | Value | Source file | JSON key | JSON value | Consistent? |
|---|---|---|---|---|---|---|
| HW2-1 | Trained attacker G, run 0 | 0.03443 | direction2_hw2/result.json | `G.run0.mean` | 0.034431229534209254 | yes |
| HW2-2 | Selected hand-written curve G | 0.03098 | direction2_hw2/result.json | `G.hw2_star.mean` | 0.03097795264637218 | yes |
| HW2-3 | D run 0 (abstract, Results, Limitations) | 0.00345 | direction2_hw2/result.json | `primary.mean` | 0.003453276887837067 | yes |
| HW2-4 | D run 0, 95% lower | 0.00295 | direction2_hw2/result.json | `primary.lo` | 0.0029510122225156017 | yes |
| HW2-5 | D run 0, 95% upper | 0.00396 | direction2_hw2/result.json | `primary.hi` | 0.003955541553158532 | yes |
| HW2-6 | D run 1 | 0.00207 | direction2_hw2/result.json | `D_by_run.run1.D_bonferroni.mean` | 0.0020716141014705085 | yes |
| HW2-7 | D run 1, simultaneous lower | 0.00149 | direction2_hw2/result.json | `D_by_run.run1.D_bonferroni.lo` | 0.0014911396750915112 | yes |
| HW2-8 | D run 1, simultaneous upper | 0.00265 | direction2_hw2/result.json | `D_by_run.run1.D_bonferroni.hi` | 0.002652088527849506 | yes |
| HW2-9 | D run 2 | 0.00202 | direction2_hw2/result.json | `D_by_run.run2.D_bonferroni.mean` | 0.0020187181421339865 | yes |
| HW2-10 | D run 2, simultaneous lower | 0.00142 | direction2_hw2/result.json | `D_by_run.run2.D_bonferroni.lo` | 0.0014171913977393392 | yes |
| HW2-11 | D run 2, simultaneous upper | 0.00262 | direction2_hw2/result.json | `D_by_run.run2.D_bonferroni.hi` | 0.002620244886528634 | yes |
| HW2-12 | Gap closed, point (%) | 71 | direction2_hw2/result.json | `share_closed.point` | 0.7141681863128921 | yes |
| HW2-13 | Gap closed, lower (%) | 68 | direction2_hw2/result.json | `share_closed.lo` | 0.6767653391521412 | yes |
| HW2-14 | Gap closed, upper (%) | 75 | direction2_hw2/result.json | `share_closed.hi` | 0.7524693488527068 | yes |
| HW2-15 | Material threshold | 0.005 | direction2_hw2/result.json | `delta` | 0.005 | yes |
| HW2-16 | New seeds | 1,024 | direction2_hw2/result.json | `n_seeds` | 1024 | yes |

HW2 design, scope and the origin of the curve shape: `docs/direction2/design/hw2.md` (sections 1, 2, 8). Selected curve: `result.json` `hw2_star`.
