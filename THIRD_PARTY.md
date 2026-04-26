# Third-Party Dependencies

This project builds on the following upstream repositories. We vendor only the scripts we modified;
the base repos are fetched separately during environment setup.

| Dependency | Repository | Commit SHA | License |
|------------|-----------|------------|---------|
| CALVIN benchmark + dataset | https://github.com/mees/calvin.git | `fa03f01f19c65920e18cf37398a9ce859274af76` | MIT |
| DeepThinkVLA | https://github.com/OpenBMB/DeepThinkVLA.git | `0b03dd35cb693e5fa8cb712be7ccbb25507de63a` | Apache-2.0 |
| openvla-oft | https://github.com/moojink/openvla-oft.git | `e4287e94541f459edc4feabc4e181f537cd569a8` | MIT |
| rd-vla | https://github.com/rd-vla/rd-vla.git | `b021f50e5cfaf7344b110f55223d5565d999454b` | Apache-2.0 |
| transformers (OFT fork) | https://github.com/moojink/transformers-openvla-oft.git | `bc339d9ad707454c0c115970db43c260067c61ab` | Apache-2.0 |

## Base model weights

| Model | Source |
|-------|--------|
| PaliGemma-3B | `google/paligemma-3b-pt-224` on Hugging Face Hub |
| OpenVLA-7B | `openvla/openvla-7b` on Hugging Face Hub |

## Dataset

CALVIN task_D_D is downloaded from the upstream CALVIN repo. It is not included here.
See `scripts/finetune/` for the expected `--data_root` path, and the CALVIN repo for
`dataset/download_data.sh`.
