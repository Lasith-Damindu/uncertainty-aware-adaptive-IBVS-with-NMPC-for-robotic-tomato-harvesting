# plantfix: plant-model validation harness (v6 hanging-fruit step 1)

Results live OUTSIDE git, under `$PLANTFIX_RESULTS`
(default `/home/jetson/ros2_ws/results/fruit_v6/plantfix`); these scripts are
the only copy of the code (the results directory links to them).

| script | what it does |
|---|---|
| `run_settle.sh NAME MODEL_DIR ANCHORS [args]` | one settle / bend run of `settle_check.py`, own gz partition, `DOMAIN` (ROS domain, default 92) and `MAXSIMS` (simulators allowed at once, default 1) |
| `settle_check.py` | the run: fruit_field + abscission node on the plant, wait until static, optional bend tests (`bend=auto`, `bend=auto:STAGE,STAGE`, `bend=fruit_NN`), `ff.<param>:=<v>` to fruit_field (e.g. `ff.remove_detached_fruit:=true`, benches only), `logall` (every knuckle during the bends), `qs` (quasi-static bend: each increment only from rest). Writes `settle.json` with its own manifest (commit, dirty files, SHA-256 of every input) |
| `gen_plants.sh` | the 10 + 10 validation plants (cherry, truss_tov) with `make_aoc_plant --cultivar` |
| `chain2.sh`, `chain3.sh`, `chain4.sh` | the step 1 validation, knock-on and quasi-static bend (`qs`) campaigns, as run |
| `pick_place_check.sh NAME old\|new` | one headless pick_place run (max_picks 4, 45 min cap); logs finger contacts/loads and colour frames with `pp_contact_logger.py` |
| `analyse_step1.py`, `analyse_pp.py`, `release_delay.py`, `xlsx_rows.py` | before/after tables, pick_place failure causes, release from the knuckle's velocity-limit signature, the recorder's xlsx without openpyxl |
| `arm_clearance.py PP_DIR [--trace F] [--stages] [--trusses RE]` | replays a pick_place run's joint states through the arm's collision primitives against the true fruit (and the trusses): which body was nearest a fruit that fell, and per stage how close the fingers and the rest of the arm came to non-target fruit |
| `make_manifest.py` | indexes a results root into `MANIFEST.json` (recorded or, for older runs, reconstructed provenance) |

One simulator at a time unless a run plan shows two are safe for that
workload (user decision 2026-10-28); `run_settle.sh` refuses otherwise.
