"""The training loop over a whole run: resuming after an interruption gives the
uninterrupted run, bit for bit, and the learning-rate schedule of Figs 5 and 6 is the
paper's at every epoch (reference values from the research trainer)."""
import json
from pathlib import Path

import pytest
import torch

import chronoprop as cp
from chronoprop import configs

SCHEDULE = Path(__file__).parent / 'fixtures' / 'schedule_reference.json'


def spikes(n, seed):
    g = torch.Generator().manual_seed(seed)
    return [((torch.rand(int(torch.randint(6, 13, (1,), generator=g)), 1, 140, generator=g) < 0.1)
             .to(torch.int16), i % 20) for i in range(n)]


@pytest.mark.parametrize('workers', [0, 2])
def test_resume_equals_uninterrupted_run(tmp_path, workers):
    """Figs 5 and 6 setting: dropout, channel jitter drawn in the loading workers, cosine
    schedule past its warm-up. Stopped after epoch 3 and resumed, the run equals the
    uninterrupted one."""
    train = cp.data.ChannelJitter(spikes(16, 0), configs.TECHNIQUES['channel_jitter'])
    val, test = spikes(8, 1), spikes(8, 2)

    def run(**kw):
        cp.set_seed(5183)
        net, info = configs.build_techniques_network('chronoprop', 'cpu', num_hidden=16)
        res = cp.train.train(net, train, test, val_data=val, batch_size=4, epochs=6,
                             lr=info['lr'], device='cpu', window_steps=info['window_steps'],
                             recurrent=True, lr_schedule='cosine_warmup', warmup_epochs=2,
                             lr_min=info['lr_min'], num_workers=workers, print_progress=False,
                             **kw)
        return res, {k: v.clone() for k, v in net.state_dict().items()}

    full, w_full = run()
    resume = str(tmp_path / 'resume.pt')
    first, _ = run(resume_path=resume, stop_after_epoch=3)
    assert len(first['train_loss']) == 3
    rest, w_rest = run(resume_path=resume)
    for k in full:
        if k != 'epoch_seconds':
            assert rest[k] == full[k], k
    assert all(torch.equal(w_rest[k], w_full[k]) for k in w_full)


def test_cosine_floor_is_the_papers():
    assert [configs.cosine_floor(a['lr']) for a in configs.TECHNIQUES_ARMS.values()] == \
        [3e-5, 1e-4, 1e-4]


@pytest.mark.skipif(not SCHEDULE.exists(), reason='schedule fixture not exported yet')
@pytest.mark.parametrize('arm', list(configs.TECHNIQUES_ARMS))
def test_schedule_matches_research_trainer(arm):
    ref = json.loads(SCHEDULE.read_text())[arm]
    lr = configs.TECHNIQUES_ARMS[arm]['lr']
    assert (lr, configs.cosine_floor(lr)) == (ref['lr'], ref['lr_min'])
    opt = torch.optim.Adam(torch.nn.Linear(2, 2).parameters(), lr=lr)
    sched = cp.train.lr_scheduler(opt, 'cosine_warmup', configs.TECHNIQUES['epochs'],
                                  configs.TECHNIQUES['warmup_epochs'], configs.cosine_floor(lr))
    ours = []
    for _ in range(configs.TECHNIQUES['epochs']):
        ours.append(opt.param_groups[0]['lr'])
        sched.step()
    assert ours == pytest.approx(ref['lrs'], rel=1e-12, abs=0)
