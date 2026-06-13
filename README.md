# Fault Classification in Rock Drills

Research workspace for fault classification experiments in rock drills.

## Layout

```text
Fault Classification in Rock Drills/
├── data/
├── outputs/
├── src/
├── configs/
├── external/
├── Dockerfile
├── requirements.txt
└── *.sh
```

## Build

```bash
cd "/home/ssd-990/soobeenkim/Fault Classification in Rock Drills"
./build_image.sh
```

## Create and enter container

```bash
./create_container.sh
./enter_container.sh
```

The container mounts this project at `/workspace/fault_classification_rock_drills`.

## Wandb

Wandb is configured through `.env`. Keep local secrets there and use `.env.example`
as the shareable template.

## Notes

- Keep raw datasets under `data/`.
- Put generated artifacts and reports under `outputs/`.
- Add experiment code under `src/`.
