PROJECT ?=
BASE = vits16_dino
BASELINES = resnet50_imagenet resnet50_moco resnet50_dino vits16_moco vits16_dino
CHECKPOINTS = $(basename $(notdir $(wildcard checkpoints/dino_ca*_step*.pt)))
RUN = uv run python

.PHONY: setup tables tiles baselines pretrain evaluate kyrgyzstan report

setup:
	uv sync

tables:
	$(RUN) tables.py

tiles:
	$(RUN) tiles.py --project $(PROJECT)

baselines:
	$(RUN) features.py $(BASELINES)
	$(RUN) probe.py $(BASELINES)
	$(RUN) stats.py $(BASE) $(filter-out $(BASE),$(BASELINES))

pretrain:
	CUDA_VISIBLE_DEVICES=0 $(RUN) pretrain.py --name dino_ca100 --fraction 1.0
	CUDA_VISIBLE_DEVICES=0 $(RUN) pretrain.py --name dino_ca50 --fraction 0.5
	CUDA_VISIBLE_DEVICES=0 $(RUN) pretrain.py --name dino_ca25 --fraction 0.25
	CUDA_VISIBLE_DEVICES=0 $(RUN) pretrain.py --name dino_ca100_lr15e5_s0 --lr 1.5e-4 --steps 4000 --warmup 300 --save-every 500 --seed 0
	CUDA_VISIBLE_DEVICES=0 $(RUN) pretrain.py --name dino_ca100_lr15e5_s1 --lr 1.5e-4 --steps 4000 --warmup 300 --save-every 500 --seed 1

evaluate:
	$(RUN) features.py $(CHECKPOINTS)
	$(RUN) probe.py $(CHECKPOINTS)
	$(RUN) stats.py $(BASE) $(CHECKPOINTS)

kyrgyzstan:
	$(RUN) kyrgyzstan.py $(BASE)

report:
	$(RUN) report.py
