# 你自己的文字，雲端 GPU 版（約 30M 參數，同 tang_char_a100）。語料要夠大（數百萬字）才撐得起這個大小，
# 否則幾輪就開始背誦；early stopping 與 time_budget_min 讓它不會空燒運算單元
out_dir = "runs/text_char_a100"
data_dir = "data/text"
batch_size, block_size = 64, 256
n_layer, n_head, n_embd, dropout = 8, 8, 512, 0.1
learning_rate, max_iters, lr_decay_iters, min_lr = 6e-4, 10000, 10000, 6e-5
eval_interval, eval_iters, log_interval = 500, 100, 100
compile = True
time_budget_min = 60
init_from = "resume"
early_stop_patience = 4
sample_prompt = "\n"
