# A3 Ultra 踩球实验

## PPO 从地面跳上球

[16 秒短片](../media/jump-short.mp4) · [完整原速回放](../media/jump-full.mp4) · [运行代码](../ball_lab/jump.py) · [训练说明](jump.md)

从地面深蹲开始，三个 PPO 网络依次控制起跳收腿、落球起身和保持平衡。没有加载旧轨迹。程序在 0.42 秒和 1.22 秒切换网络。球能自由滚动，最终仍有漂移。机器人上身锁定，依赖仿真状态。11 个测试起点中有 9 个平衡了 30 秒。

安装下方依赖后运行 python -m ball_lab.jump。加上 --offset-mm -10 可以重现失败。

## 球顶起步实验

先看 [12 秒对比](../media/footwork.mp4)。两边从同一份平衡策略继续训练。左侧轻微屈膝，双脚几乎贴球滑动。右侧加大屈膝幅度，并奖励单脚离球时另一只脚靠近球面。参考节奏由程序给出，PPO 学习关节修正。右侧能交替抬脚，也出现了抬脚过高、身体倾斜和横向漂移。

双击根目录 Explorer.html，切换策略和噪声，看球状态延迟如何影响平衡。图里 30 秒代表达到测试上限。每次从球顶同一姿势开始，仿真能直接读球状态。没有真机验证。

用 Python 3.12 在根目录执行下列命令。去掉 --live 可只看数据。

~~~sh
python -m pip install -r requirements.txt
python -m ball_lab run --policy lift_0650 --live
python -m ball_lab.score track_0650 lift_0650 lift_0700
python -m ball_lab run --policy step --delay-ms 40 --noise-mm 2 --predict
~~~

[训练说明](training.md) 提供从头训练、续训、导出和渲染流程。[跳下视频](../media/A3-Dismount-20s.mp4) 来自另一个混合控制器，跳下部分单独优化。不能把它归到 PPO 的能力里。

## 早期版本 · 轨迹优化上球

[原速完整视频](../media/mount-full.mp4) · [慢放短片](../media/mount-short.mp4) · [算法与复现](mount.md)

机器人从地面深蹲起跳，向后跳上自由球，再起身。前 1.58 秒由离线优化的关节目标控制，之后由 PPO 接管。原平衡策略接手后 0.80 秒失稳，新策略跑满 30 秒。球仍在缓慢移动。上身锁定，没有用手攀爬。

在项目根目录运行 python -m ball_lab.mount balance catch_0825 即可比较。球靠近 5 毫米就可能导致失败，用 python -m ball_lab.mount --offset-mm 5 可以复现。
