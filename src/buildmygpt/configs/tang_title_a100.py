# 全唐詩任務微調 A100 版：從 tang_char_a100 接著訓練。尚未在 A100 實測
# Colab notebook 的 out_dir 在 Drive 上，所以 EXTRA_ARGS 要指定預訓練 ckpt 的實際位置，例如：
#   init_ckpt=/content/drive/MyDrive/buildMyGPT/runs/tang_char_a100/ckpt.pt
out_dir = "runs/tang_title_a100"
data_dir = "data/tang"
task = "pairs"
init_from, init_ckpt = "finetune", "runs/tang_char_a100/ckpt.pt"
batch_size, block_size = 64, 256
dropout = 0.1
learning_rate, max_iters, lr_decay_iters, min_lr, warmup_iters = 1e-4, 3000, 3000, 1e-5, 100
eval_interval, eval_iters, log_interval = 250, 100, 100
compile = True
time_budget_min = 30
