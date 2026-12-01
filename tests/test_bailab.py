"""Checks. Run: python -m tests.test_bailab"""
import torch

from bailab.core import lif, load_dataset, poisson_encode
from bailab.features import STDPLayer
from bailab.learners import AGREL, ActorCritic, SpikingHidden


def test_agrel_equals_backprop_of_chosen_output():
    """The local AGREL update must equal gradient descent on 1/2 (r - Q_a)^2 (Pozzi et al.)."""
    torch.manual_seed(0)
    ag = AGREL(6, 3, hidden=(5, 4), eta=0.1)
    ag.W = torch.randn(3, 4)
    h, a, r = torch.rand(7, 6), torch.randint(0, 3, (7,)), torch.randint(0, 2, (7,)).float()
    params = [p.clone().requires_grad_(True) for p in ag.V + ag.b + [ag.W, ag.c]]
    V, b, W, c = params[:2], params[2:4], params[4], params[5]
    x = h
    for Vl, bl in zip(V, b):
        x = torch.relu(x @ Vl.T + bl)
    Q = x @ W.T + c
    loss = 0.5 * ((r - Q.gather(1, a[:, None]).squeeze(1)) ** 2).sum() / len(h)
    loss.backward()
    expected = [p.detach() - 0.1 * p.grad for p in params]
    ag.update(h, a, r)
    got = ag.V + ag.b + [ag.W, ag.c]
    for e, g in zip(expected, got):
        assert torch.allclose(e, g, atol=1e-5), (e - g).abs().max()


def test_lif_fires_more_with_more_input():
    I = torch.full((50, 1, 3), 0.0)
    I[:, 0, 1], I[:, 0, 2] = 0.2, 0.6
    S, _ = lif(I)
    c = S.sum(0)[0]
    assert c[0] == 0 and 0 < c[1] < c[2]


def test_poisson_rate():
    s = poisson_encode(torch.full((1, 1000), 0.8), 200)
    assert abs(s.mean().item() - 0.4) < 0.02


def test_stdp_learns_without_blowing_up():
    ds = load_dataset("digits", torch.device("cpu"))
    f = STDPLayer(64, n=50, X=ds.Xtr)
    f.pretrain(ds.Xtr[:300], epochs=1)
    r, _ = f.run(ds.Xtr[:50])
    assert torch.isfinite(f.W).all() and (f.W >= 0).all() and r.sum() > 0


def test_learners_run_and_stay_finite():
    torch.manual_seed(0)
    h = torch.rand(16, 20)
    a, r = torch.randint(0, 10, (16,)), torch.randint(0, 2, (16,)).float()
    for L in [ActorCritic(20, 10), SpikingHidden(20, 10, hidden=30, X=h), SpikingHidden(20, 10, hidden=30, X=h, credit="pg", feedback="random")]:
        for _ in range(5):
            pi, cache = L.act(h, True)
            L.learn(h, cache, a, r, None)
        assert torch.isfinite(L.act(h, False)[0]).all()


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); n += 1; print("ok  ", name)
    print(f"{n} checks passed")
