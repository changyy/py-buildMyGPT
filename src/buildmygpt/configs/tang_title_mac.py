# 全唐詩任務微調：給一首詩的內文，寫出詩題。先跑 tang_char_mac 預訓練，再從它的 ckpt 接著訓練
# task = "pairs"：資料是「內文 + \n題： + 詩題 + \n」，loss 只算詩題
out_dir = "runs/tang_title_mac"
data_dir = "data/tang"
task = "pairs"
init_from, init_ckpt = "finetune", "runs/tang_char_mac/ckpt.pt"
batch_size, block_size = 32, 128
dropout = 0.1
learning_rate, max_iters, lr_decay_iters, min_lr, warmup_iters = 3e-4, 1000, 1000, 3e-5, 50
eval_interval, eval_iters, log_interval = 100, 50, 100
