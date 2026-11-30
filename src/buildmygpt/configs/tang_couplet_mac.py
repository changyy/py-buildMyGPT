# 對聯微調：上聯 → 下聯（律詩的頷聯、頸聯）。先跑 tang_char_mac 預訓練、prepare couplets，再從它的 ckpt 接著訓練
# 一筆 = 上聯 + \n下聯： + 下聯 + \n，loss 只算下聯；一筆最多 20 個字，block 32 就夠
out_dir = "runs/tang_couplet_mac"
data_dir = "data/tang_couplet"
task = "pairs"
init_from, init_ckpt = "finetune", "runs/tang_char_mac/ckpt.pt"
batch_size, block_size = 64, 32
dropout = 0.1
learning_rate, max_iters, lr_decay_iters, min_lr, warmup_iters = 3e-4, 3000, 3000, 3e-5, 50
eval_interval, eval_iters, log_interval = 100, 50, 100
early_stop_patience = 4
