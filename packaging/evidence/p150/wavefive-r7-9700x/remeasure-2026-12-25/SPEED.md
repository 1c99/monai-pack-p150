# p150a speed, 2026-12-25

Times of this port on one Tenstorrent Blackhole p150a. tt-metal v0.81.0-rc1, commit `18b718f8cc9c9f15ecec754e28489d1dc915dd81`. Batch 1. Measured 2026-12-25 on the test PC.

The reference records in this repository hold CPU times. They show how long it took to make the references on a loaded PC. They are not a speed comparison.

| what is timed | input | median | device extract | field |
| --- | --- | --- | --- | --- |
| Swin UNETR, one 96^3 tile, end to end: from the fp32 input in memory to the fp32 logits in memory, including the transfers to and from the card (median) | a 96^3 tile of Task09 spleen_7 | 176.7 ms | [`bench_swin_tile_canonical.device.json`](bench_swin_tile_canonical.device.json) | `median.host_to_host_s` |
| Swin UNETR, the same tile, device forward alone (median) | the same tile | 160.0 ms | [`bench_swin_tile_canonical.device.json`](bench_swin_tile_canonical.device.json) | `median.device_forward_s` |
| RetinaNet, one 128 x 128 x 64 crop, end to end: from the fp32 input in memory to the fp32 head outputs in memory, including the transfers to and from the card (median) | a 128 x 128 x 64 crop of TotalSegmentator s0735 | 79.5 ms | [`bench_lung_crop_canonical.device.json`](bench_lung_crop_canonical.device.json) | `median.host_to_host_s` |
| RetinaNet, the same crop, device forward alone (median) | the same crop | 62.7 ms | [`bench_lung_crop_canonical.device.json`](bench_lung_crop_canonical.device.json) | `median.device_forward_s` |

## How it was measured

`code/scripts/bench.py --what swin_tile` or `lung_crop` in the canonical environment (`dev/env.sh`, `dev/canonical.sh`), profile `accurate`, run by `tools/mp_run.sh bench`: a warm-up, then 5 timed rounds. The exact command, load and clock of each run are in [`swin_tile_canonical.meta.json`](swin_tile_canonical.meta.json) and [`lung_crop_canonical.meta.json`](lung_crop_canonical.meta.json). One CPU core was busy with an unrelated job during the runs.

## Device extracts

Each extract holds the device, accuracy or equality fields, or the device lines, of its source. Where a source also holds CPU timings or their ratio, the full file is kept in the development record. Device values are copied unchanged.

| extract | source file | sha256 of the source |
| --- | --- | --- |
| [`../m2/retina_dev3.device.json`](../m2/retina_dev3.device.json) | `retina_dev3.json` | `2c9ea42cc01bb95940ab9af518c58d24540386b1428581f41d469a80bdda7c30` |
| [`../m2/retina_dev_fast.device.json`](../m2/retina_dev_fast.device.json) | `retina_dev_fast.json` | `dee685e3b39996cd2830a58e18035069620db0e05e47f4727cb9c779e2333cd3` |
| [`../m2/retina_dev_warm.device.json`](../m2/retina_dev_warm.device.json) | `retina_dev_warm.json` | `5905ecb5f52345b487954ab7d72440efa8fd7fd3a66ecb8c87a6b2413d9be4cd` |
| [`../m2/swin_dev1.device.json`](../m2/swin_dev1.device.json) | `swin_dev1.json` | `4269973dd7c07a1814003d47a89130b588d629cb6c6dd48a458295bd5c7e257b` |
| [`../m2/swin_dev_fast.device.json`](../m2/swin_dev_fast.device.json) | `swin_dev_fast.json` | `bc2e11d31e7aefe1f020dc13339973e063b85b0f21eb32e7e213d147444affae` |
| [`../m2/swin_dev_s0235B.device.json`](../m2/swin_dev_s0235B.device.json) | `swin_dev_s0235B.json` | `f0d637a343aec46a51e073e2df744f54e72341d53564a80e6082f0c3a05d3d87` |
| [`../m2/swin_dev_warm.device.json`](../m2/swin_dev_warm.device.json) | `swin_dev_warm.json` | `d819fd3c60b2e5846e83f6800f387428d2c15486fb10fdb2f583d42548f388ad` |
| [`../m2/volumes_dev_s0235.device.json`](../m2/volumes_dev_s0235.device.json) | `volumes_dev_s0235.json` | `604e6d9fd7ff319af309f1dad9db16898c040656b5bd1c8cbb14e60ec676b20b` |
| [`../m2/window_dev.device.json`](../m2/window_dev.device.json) | `window_dev.json` | `f20016da30a813515e3f028775a773ab630311df8c02d1d397a785369aec9da0` |
| [`../m3/reported/bench_lung_crop_canonical.device.json`](../m3/reported/bench_lung_crop_canonical.device.json) | `bench_lung_crop_canonical.json` | `318af0088f50ec2bdab0cae8f3ae96664204ba8e22114ab8336054e8c461a47c` |
| [`../m3/reported/bench_lung_crop_plain.device.json`](../m3/reported/bench_lung_crop_plain.device.json) | `bench_lung_crop_plain.json` | `fc945dcc90c599e8284870d5122e7257b6579a59a5e557a05c13a70bde9ec9bb` |
| [`../m3/reported/bench_lung_window_device.device.json`](../m3/reported/bench_lung_window_device.device.json) | `bench_lung_window_device.json` | `ea18dc33db42ddfd7a69d9003c9e3ea4436e7f34f1269c2ce55b1329379695ca` |
| [`../m3/reported/bench_swin_tile_canonical.device.json`](../m3/reported/bench_swin_tile_canonical.device.json) | `bench_swin_tile_canonical.json` | `12c0c91d215cde10f01895f1a545420dfd0f772c088544f3e541db80adbcfd39` |
| [`../m3/reported/bench_swin_tile_plain.device.json`](../m3/reported/bench_swin_tile_plain.device.json) | `bench_swin_tile_plain.json` | `b5c9c9567410dfad26969d8e9bad4e936e62c3a5bacad339787c288a805d0a7b` |
| [`../m3/reported/volume_spleen7_plain.device.json`](../m3/reported/volume_spleen7_plain.device.json) | `volume_spleen7_plain.json` | `0a7967dc70c0b2e1f64a4d3bc98669f2014649e69fd2ccd571fd97227ff0fc24` |
| [`../m3/reported/volumes_canonical.device.json`](../m3/reported/volumes_canonical.device.json) | `volumes_canonical.json` | `722de4a825f180756494e804a8d2acf05ebe907756e78e8df9346f7ffafd0e32` |
| [`bench_lung_crop_canonical.device.json`](bench_lung_crop_canonical.device.json) | `bench_lung_crop_canonical.json` | `53531b98de0c361e4ae92a7f57de1af0d6ba1aee123a4998951649bd691db772` |
| [`bench_lung_crop_plain.device.json`](bench_lung_crop_plain.device.json) | `bench_lung_crop_plain.json` | `6badc828d12701430c7a9fced6224744b8f328caac1128407af2d9b3acb0bf6d` |
| [`bench_swin_tile_canonical.device.json`](bench_swin_tile_canonical.device.json) | `bench_swin_tile_canonical.json` | `cacaf6e0e4506ccca878ed71dc92700d265bd38a3711c1362708a320700c0740` |
| [`bench_swin_tile_plain.device.json`](bench_swin_tile_plain.device.json) | `bench_swin_tile_plain.json` | `89d60a38560bdc03c558426e6b73231142bc82eaf1595e676ee638e88a1377de` |
| [`lung_crop_canonical.device.log`](lung_crop_canonical.device.log) | `lung_crop_canonical.log` | `53492c271531aeffb410436a2f8158310fe8b8cbc603f4d0159567def6b697bb` |
| [`lung_crop_plain.device.log`](lung_crop_plain.device.log) | `lung_crop_plain.log` | `444fd8d2bc61a5cbba88c268e997bb911fa7c883f8a4039408f8957af6571bbd` |
| [`swin_tile_canonical.device.log`](swin_tile_canonical.device.log) | `swin_tile_canonical.log` | `88d5f1a2f57372b6aae1cc6f560078fe2b1e85853d3fdc289de329d7d5297406` |
| [`swin_tile_plain.device.log`](swin_tile_plain.device.log) | `swin_tile_plain.log` | `3035dd7994362d12e6bd4971c0a0bfe8194ee099802604fc974f18134ab58dca` |

## Files not in this repository

These files hold CPU timings only. Each is kept in the development record.

| file | sha256 |
| --- | --- |
| `../m2/lung_window_cpu_probe.txt` | `ea23e1d343eed17161db8dd972009b1ad10c1b312fdede004e18681767d3072d` |
| `../m3/reported/lung_window_cpu_canonical_s0735.txt` | `4e8418b18365fc3e2dc445d95399ec0b97b632aaa3ae4b8f3c91ecca6cbf64a0` |
| `threads_lung.json` | `8b65491c4b2b0c2c9dda044c0fc1daa891d15af73dd1fd922fc350f81eefcb98` |
| `threads_lung.log` | `690fb138f8d78986c569d29940c0402f5a094610cebf0e91a1519d3d951cd6e3` |
| `threads_lung.meta.json` | `8f142dc68c3c33a02503c52f53b12ecb080f157b2e320aa748052f8aeb635dfb` |
| `threads_lung.tel.csv` | `10d33453d24a30597afcc169a03c410a829703c41b097aa4696bdb93c544f5e3` |
| `threads_swin.json` | `6726ad71745934c613e062f6d97305263658af6595ac030d0e4dc83148917514` |
| `threads_swin.log` | `6d3741ed67b9c93027bd7d65c439e2f3fa0874fcd94bef63ff0b555eb94be55b` |
| `threads_swin.meta.json` | `eb6b4df64856eccac12aafa4a6c306ca8ffd41f9ae7d6eb1b6f3c5d5c928c4c6` |
| `threads_swin.tel.csv` | `5ee2a0942e1459fc1b169140df3fc197567b8cd98fcc45a99a2b60b113a6fe34` |
