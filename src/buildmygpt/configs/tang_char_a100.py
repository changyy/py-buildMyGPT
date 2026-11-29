# 全唐詩預訓練 A100 版（約 30M 參數）。尚未在 A100 實測，數值是起點，跑過後依 log 調整
out_dir = "runs/tang_char_a100"
data_dir = "data/tang"
batch_size, block_size = 64, 256
n_layer, n_head, n_embd, dropout = 8, 8, 512, 0.1
learning_rate, max_iters, lr_decay_iters, min_lr = 6e-4, 10000, 10000, 6e-5
eval_interval, eval_iters, log_interval = 500, 100, 100
compile = True
time_budget_min = 60
init_from = "resume"
sample_prompt = "春望\n"
early_stop_patience = 4   # val loss 連續 4 次 eval（2,000 步）沒進步就停：雲端 GPU 依時間計費，不必付錢讓模型背書
