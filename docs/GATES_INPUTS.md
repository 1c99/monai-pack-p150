# Gate inputs (docs/GATES.md section 7 step 2)

Made once on the WAVEFIVE CPU by `code/scripts/make_inputs.py` at c2616ba (MONAI 1.6.2, torch 2.11.0+cpu), 2026-12-25, before any
reference or device output on any of them. This file adds hashes only; it changes nothing in docs/GATES.md. The
input files stay in the git-ignored `eval/cache/inputs/`; `index.json` there (sha256 below) holds the same records.
`tensor_sha256` = sha256 of the tensor as little-endian float32 bytes (`refmanifest.tensor_sha256`).

## Swin UNETR tiles [1, 1, 96, 96, 96]

| split | case | source | source sha256 | preprocessed volume | volume tensor_sha256 | tile | start | tile tensor_sha256 | file sha256 |
|---|---|---|---|---|---|---|---|---|---|
| dev | `msd:spleen_2` | `imagesTr/spleen_2.nii.gz` | `56c3d53d2b3cc2cf3c0eb899b9e94a536ad714cb1534d44dc477956fce49efad` | 272x272x224 | `a1a993e696517e2e31f806e8385140cf27cbd4c9d3ba3e7bc47dceff0072d5c9` | A | (88, 88, 64) | `f124516981bbe5d2ab2c27bf58fd8a788ebf9373f6cf53cfcb431d4f0279d802` | `fe05749e5e0365741a7243928ab8cc5c7f1f2d2dd766be63bca533b7980959cd` |
| dev | `msd:spleen_2` | `imagesTr/spleen_2.nii.gz` | `56c3d53d2b3cc2cf3c0eb899b9e94a536ad714cb1534d44dc477956fce49efad` | 272x272x224 | `a1a993e696517e2e31f806e8385140cf27cbd4c9d3ba3e7bc47dceff0072d5c9` | B | (112, 64, 88) | `00d6ecd2e218b4bb90615b6c0a28fc90b61ca83d5512cf1a3761e0b165951025` | `df7fdd5b46cf08a8ac1ba7b060bb0b89f1e93c6ce28f6eafe7c1270f6f8c90bf` |
| dev | `totalseg:s0235` | `s0235/ct.nii.gz` | `35e3506c6ecb4b499e2376daf0e4eec5d24839e267b6aeb0f7434b5235fdfca3` | 202x163x184 | `81acc0d47fe9f59bba18463ef380139321c1c96a03f8516ef0d2da9fab796647` | A | (53, 33, 44) | `531daa60c8d5b3a5d40466ae7128901039ccf6e14e7188710cb8c616416f1440` | `4d99ddc6827e1aacf3438112c535a42b6fe30a918ca6fe0053d960e8a80a3093` |
| dev | `totalseg:s0235` | `s0235/ct.nii.gz` | `35e3506c6ecb4b499e2376daf0e4eec5d24839e267b6aeb0f7434b5235fdfca3` | 202x163x184 | `81acc0d47fe9f59bba18463ef380139321c1c96a03f8516ef0d2da9fab796647` | B | (77, 9, 68) | `68e6c2eeec1a14718332ce7e1cb4b4f68f2d68202d2d4c0a40c5c4290f048808` | `c3c142237a6a0230a3ad9b45a90d574ab4a29d030610cbe25a87137075dd7ba8` |
| gate | `msd:spleen_7` | `imagesTs/spleen_7.nii.gz` | `73c3776a4016939618dfe6bc66ef6c2fe09d04eef076b8ae75c7a998069c23af` | 334x334x142 | `45f273dfb6d591f8d1c13357abdc314c555b9e08c803551d89c78180343e510c` | A | (119, 119, 23) | `e265f5314377e95e7931b5a96d828623f5ad6d4024964f450104c7a44ca14574` | `78841017fba15cf7a69e2d5af4c4231c6610044c1d834758d3735ca1038d4617` |
| gate | `msd:spleen_7` | `imagesTs/spleen_7.nii.gz` | `73c3776a4016939618dfe6bc66ef6c2fe09d04eef076b8ae75c7a998069c23af` | 334x334x142 | `45f273dfb6d591f8d1c13357abdc314c555b9e08c803551d89c78180343e510c` | B | (143, 95, 46) | `67fcf9d5aa4052367da97737776ffb36f637b543a41fe229b4d4c9c7d5083540` | `184daadd8383d26bdb4b414c0bfb87f3a584005c7c8b2fe1a4fb7377bf26e399` |
| gate | `msd:spleen_11` | `imagesTs/spleen_11.nii.gz` | `14d3edfadaa761d52a468ec06423fd4a48a2028d60c053629d0b6d378917f87f` | 272x272x126 | `8cadcaf7a0d38daefeac8f941eb15ada45d724f1fd6648b91c07b3b481db8462` | A | (88, 88, 15) | `38a82af060586feb3c08c26fdcbd709c888d27ddd69bd4e337bcdd02b23086f2` | `15f433cf7afa020d64a7323bc2939a2ae9b71453adb9e875f612367e6b722884` |
| gate | `msd:spleen_11` | `imagesTs/spleen_11.nii.gz` | `14d3edfadaa761d52a468ec06423fd4a48a2028d60c053629d0b6d378917f87f` | 272x272x126 | `8cadcaf7a0d38daefeac8f941eb15ada45d724f1fd6648b91c07b3b481db8462` | B | (112, 64, 30) | `37edd7c60a39b88e4c9d2991898e30314ac0d18a76be92b5012eab74aeeb5b11` | `af6284d0f112ff4aa14becffdc15fd1cadabc10f9eb08929737f918afaafb62a` |
| gate | `totalseg:s0450` | `s0450/ct.nii.gz` | `4e83303ee732173c56087b82e35df53a4a78669e062b4dc3a40d91786c2c9a70` | 213x213x179 | `82c8897fd357b7f24ce4b02e00c9fc0bfe406ab122c6252ea87fb1d660d5de09` | A | (58, 58, 41) | `a3b8834bbf5132afc2664f242a2195ebb0574410415a46c4d6573e985936fa06` | `e16c30ebd8d0f3638c578ab1c97b52991b98e2ca41fb6d79172cb0ad439bc563` |
| gate | `totalseg:s0450` | `s0450/ct.nii.gz` | `4e83303ee732173c56087b82e35df53a4a78669e062b4dc3a40d91786c2c9a70` | 213x213x179 | `82c8897fd357b7f24ce4b02e00c9fc0bfe406ab122c6252ea87fb1d660d5de09` | B | (82, 34, 65) | `3a972d0a45e4098fc25a3f7809d23303131c04e27f31eae1d0753eca88ac9038` | `888b5a92e3e16619d67cbe007f176f0f023c477a50964ab0fbcffa13281af08c` |

## RetinaNet crops [1, 1, 128, 128, 64]

| split | case | source | source sha256 | preprocessed volume | volume tensor_sha256 | tile | start | tile tensor_sha256 | file sha256 |
|---|---|---|---|---|---|---|---|---|---|
| dev | `totalseg:s0753` | `cases/totalseg_s0753_ct.nii.gz` | `28f6f4b857501a6558bba13465e42c74948bd5d408cabf71a1b4787e9eb0fcaf` | 464x464x231 | `be3610f29f07a8971e01e01d0ddc25efe6bd0b38612bada3f96189bccd321860` | crop | (168, 168, 83) | `5726b80e5e0fd38cdae2173e2cfe47c9484f7a4a515a80b42dfd7d43d5b3a432` | `f4576bc5c7f8d95304de354beab93995c6891aafe142b884ef1987f13506b4aa` |
| gate | `totalseg:s0735` | `s0735/ct.nii.gz` | `ce98ebd487bfc52dd8cb7595f6a84e8b48a579cfe6c592dc14cef9aefecfad1d` | 487x289x275 | `03e07b55f98329336050d44e2b05796dd8331f76bc828faf48d62a70d8594c6e` | crop | (268, 73, 106) | `c4e58ba1f390b8b3e0f83807cf94f143bacd9120ad277d336838a91b78fdd139` | `884a8a1767356884fed0d38009fc61c693d3c8294082bb8ba74908f467332993` |
| gate | `totalseg:s0802` | `s0802/ct.nii.gz` | `b44a92728b4278eca77093cbda0c358d55964c693f15fe006f6a6fc9e480fe6c` | 432x357x212 | `14c92745f6ff2de46cecd5c2be9643f5959618a7f3b4321259eb3421a5903f93` | crop | (245, 109, 75) | `a5e82e4e66406c35ac1735b929551adff511951486747267393e55815e47dde8` | `f8ea84f5efed27156f9a36d9856bc495b7c4b23aca837571d431ea02163faf55` |
| gate | `totalseg:s0829` | `s0829/ct.nii.gz` | `b4068e51b840a805c78a1d3ea4fc1be8bcee0716b9698b07f8c2bb4e508885d4` | 451x366x248 | `2db86065b73dbbacd63cd2bc6d74f9b3b7e5543d5c35fdb21fa177390baa2450` | crop | (248, 97, 91) | `cbcc8cd88802ad29deefc649c76bfcaf673ee46bb69093928b2b3dc8df2f4424` | `0af59eb1a2f223547fbdc0145f9afd6b6d403b5e23a652e6f7c40b5fd2a642eb` |
| gate | `totalseg:s1176` | `s1176/ct.nii.gz` | `23a8f49f7b4c9736014d16de2fca003e43ee1bfa1d5f0db3022e8fffa5ee168b` | 475x475x319 | `572b3121f93920137f6ae5c3e1685b10c7a30fd335aeb0dbf7cb5a6705fe979e` | crop | (267, 163, 165) | `dc51b2e18487ff5a301de014352c8772ffb5c0674a5e9c771d0e6fa00743916b` | `0c2c1d1dd7f5001c7c36ec9198078759b857af1a073174209ff789f6d06e0c60` |

## Right-lung masks (crop centres, gate cases)

| case | centroid (preprocessed grid) | voxels | mask | sha256 |
|---|---|---|---|---|
| `totalseg:s0735` | (332.60, 137.86, 138.65) | 3202366 | `s0735/segmentations/lung_upper_lobe_right.nii.gz` | `e967eb76f760231999b4089dcbd29d4ec31e15f43f52f9be236097fa25c31d91` |
| `totalseg:s0735` | (332.60, 137.86, 138.65) | 3202366 | `s0735/segmentations/lung_middle_lobe_right.nii.gz` | `398ce30bbb220d32c8499305b0d28b0735777994ce787b2fd1d832086287376d` |
| `totalseg:s0735` | (332.60, 137.86, 138.65) | 3202366 | `s0735/segmentations/lung_lower_lobe_right.nii.gz` | `f7b132adaecc06c41657cfe9e6d8e9eab228a7fe80987db0453618001becb86a` |
| `totalseg:s0802` | (309.44, 173.44, 107.55) | 3144322 | `s0802/segmentations/lung_upper_lobe_right.nii.gz` | `495b7c55cd2eb9e622137668b828fd44086287b22acef8a2a856f63cd0fb687b` |
| `totalseg:s0802` | (309.44, 173.44, 107.55) | 3144322 | `s0802/segmentations/lung_middle_lobe_right.nii.gz` | `f7095d10d8859c1b0fdc67069523448abbf9a76f7bc0a24c91d15fdfcf6344a2` |
| `totalseg:s0802` | (309.44, 173.44, 107.55) | 3144322 | `s0802/segmentations/lung_lower_lobe_right.nii.gz` | `92548fb258f07c4e4ac71a703b97cd4534d5fe67afe81f2506f8354ea2743dde` |
| `totalseg:s0829` | (312.46, 161.68, 123.94) | 4428670 | `s0829/segmentations/lung_upper_lobe_right.nii.gz` | `a75d4161299f006aa31162247e17d85e3ac3945955912775c7c26aee9a05f016` |
| `totalseg:s0829` | (312.46, 161.68, 123.94) | 4428670 | `s0829/segmentations/lung_middle_lobe_right.nii.gz` | `22dc30ee48047fce3a8d55a5738660be43174a3db01d08e295446069a28ef407` |
| `totalseg:s0829` | (312.46, 161.68, 123.94) | 4428670 | `s0829/segmentations/lung_lower_lobe_right.nii.gz` | `528c2e458b476594094a2cd18226a5607c4eb6d74cab9ce28e84b527d12af95b` |
| `totalseg:s1176` | (331.90, 227.32, 197.34) | 3410019 | `s1176/segmentations/lung_upper_lobe_right.nii.gz` | `a4bc49b22eb51c535359aa5a58cf031b940ba5b1028615e2693a4471cab6d9fb` |
| `totalseg:s1176` | (331.90, 227.32, 197.34) | 3410019 | `s1176/segmentations/lung_middle_lobe_right.nii.gz` | `35c981733ddeed120b8d16066b0cdaab108b5619546ba3752f0d0d14323f6f16` |
| `totalseg:s1176` | (331.90, 227.32, 197.34) | 3410019 | `s1176/segmentations/lung_lower_lobe_right.nii.gz` | `790fb20cee8bd7745b9cdfa7b40cbddfac99e138be797fd24356a831fb9bf94c` |

`eval/cache/inputs/index.json` sha256: `6c39c0d6fb52fefb45a6619d8619d2511519dded611dc503a411e8a4401b054c`
