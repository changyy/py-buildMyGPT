# Mac (Apple Silicon, MPS) 煙霧測試：約 1～2 分鐘，確認管線會動、loss 會降
# 參考值（MacBook M1 32GB RAM）：2000 iters 約 1.2 分鐘，val loss ≈ 1.66，約 150k tok/s
out_dir = "runs/shakespeare_char_mac"
data_dir = "data/shakespeare_char"
batch_size, block_size = 32, 128
n_layer, n_head, n_embd, dropout = 4, 4, 128, 0.0
learning_rate, max_iters, lr_decay_iters, min_lr = 1e-3, 2000, 2000, 1e-4
eval_interval, eval_iters, log_interval = 250, 50, 100
sample_prompt = "ROMEO:"
