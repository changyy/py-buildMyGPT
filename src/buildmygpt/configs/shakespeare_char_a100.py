# A100 基準：與 Karpathy nanoGPT README 的 shakespeare-char 設定相同（約 10.6M 參數）
# 用來確認 Colab A100 的吞吐與 MFU 是否正常，再跑自己的語料
out_dir = "runs/shakespeare_char_a100"
data_dir = "data/shakespeare_char"
batch_size, block_size = 64, 256
n_layer, n_head, n_embd, dropout = 6, 6, 384, 0.2
learning_rate, max_iters, lr_decay_iters, min_lr = 1e-3, 5000, 5000, 1e-4
eval_interval, eval_iters, log_interval = 250, 200, 50
compile = True
time_budget_min = 20
sample_prompt = "ROMEO:"
early_stop_patience = 4   # val loss 連續 4 次 eval（2,000 步）沒進步就停：雲端 GPU 依時間計費，不必付錢讓模型背書
