import numpy as np
import torch


class OnePoleBallistics(torch.autograd.Function):
    """어택과 릴리즈를 선택한 뒤 직전 프레임의 감쇄량과 섞는다.

    순전파에서 선택한 계수 a를 저장한다. 역전파는 마지막 프레임부터
    s[t] = grad_out[t] + a[t+1] * s[t+1]을 계산해 긴 연산 그래프를 피한다.
    """

    @staticmethod
    def forward(ctx, target_gr, a_att, a_rel):
        g = target_gr.detach().cpu().numpy().astype(np.float64)
        att = float(a_att)
        rel = float(a_rel)

        n = g.shape[0]
        y = np.empty(n, dtype=np.float64)
        a = np.empty(n, dtype=np.float64)

        y_prev = 0.0
        for t in range(n):
            gt = g[t]
            at = att if gt < y_prev else rel
            y_prev = at * y_prev + (1.0 - at) * gt
            y[t] = y_prev
            a[t] = at

        ctx.save_for_backward(torch.from_numpy(a))
        ctx.dtype = target_gr.dtype
        ctx.device = target_gr.device
        return torch.from_numpy(y).to(device=target_gr.device, dtype=target_gr.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (a_t,) = ctx.saved_tensors
        a = a_t.numpy()
        go = grad_output.detach().cpu().numpy().astype(np.float64)

        n = a.shape[0]
        grad_g = np.empty(n, dtype=np.float64)
        s_next = 0.0
        for t in range(n - 1, -1, -1):
            # s[t] = grad_out[t] + a[t+1]*s[t+1]
            s = go[t] + (a[t + 1] * s_next if t + 1 < n else 0.0)
            grad_g[t] = (1.0 - a[t]) * s
            s_next = s

        grad = torch.from_numpy(grad_g).to(device=ctx.device, dtype=ctx.dtype)
        return grad, None, None
