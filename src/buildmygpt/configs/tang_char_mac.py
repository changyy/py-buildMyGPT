# 全唐詩預訓練（語言模型）：先學「唐詩怎麼寫」。資料：buildmygpt prepare poetry → data/tang
# 每首詩在語料裡是「詩題\n內文\n\n」；模型刻意維持小（4 層、192 維），Mac 上幾分鐘就能跑完
out_dir = "runs/tang_char_mac"
data_dir = "data/tang"
batch_size, block_size = 32, 128
n_layer, n_head, n_embd, dropout = 4, 4, 192, 0.1
learning_rate, max_iters, lr_decay_iters, min_lr = 1e-3, 3000, 3000, 1e-4
eval_interval, eval_iters, log_interval = 250, 50, 100
sample_prompt = "春望\n"
