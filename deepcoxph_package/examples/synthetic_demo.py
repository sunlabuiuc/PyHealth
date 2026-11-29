"""Small runnable architecture comparison using synthetic survival outcomes."""
import torch
from deepcoxph.training import train_dcph
from deepcoxph import fit_breslow_hazard, predict_survival

def main():
    torch.manual_seed(2026)
    x = torch.randn(80, 3)
    t = torch.exp(-x[:, 0]) * 10
    d = (torch.rand(80) > .3).float()
    for hidden in [(32,), (64,)]:
        model, history = train_dcph(x[:60], t[:60], d[:60], x[60:], t[60:], d[60:], hidden_layers=hidden, max_epochs=10, verbose=False)
        bt, bh = fit_breslow_hazard(model, x[:60], t[:60], d[:60])
        pred = predict_survival(model, x[60:], [5, 10, 20], bt, bh)
        print(hidden, 'validation Cox loss:', history['best_val_loss'], 'prediction shape:', pred.shape)
if __name__ == '__main__':
    main()
