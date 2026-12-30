import net
import numpy as np

def evaluate(label, use_nn=True, use_schedule=True, use_feedback=True):
    saved_nn = net.neural
    saved_w = net.W.copy()
    try:
        if not use_nn:
            net.neural = lambda s, x: np.zeros((len(s), 6))
        if not use_feedback:
            net.W[:,:,:5] = 0
        schedule = np.load('learned.npz')['B']
        if not use_schedule:
            schedule = np.zeros_like(schedule)
        state = net.s0[None]
        memory = np.zeros((1,6))
        for i, bias in enumerate(schedule.repeat(5, axis=0)):
            state, memory, _, _ = net.step(state, memory, i, bias)
            if state[0,3] < 2.13:
                break
        dt = state[0,0]
        print(f'{label},{dt:.2f},{state[0,20]-.04:.5f},{state[0,3]:.4f}')
        return dt
    finally:
        net.neural = saved_nn
        net.W[:] = saved_w
if __name__ == '__main__':
    print('configuration,seconds,ball_dx_m,final_pelvis_height_m')
    assert evaluate('full') > 29.99
    evaluate('no_network',use_nn=False)
    evaluate('no_timed_offsets',use_schedule=False)
    evaluate('no_linear_feedback',use_feedback=False)
