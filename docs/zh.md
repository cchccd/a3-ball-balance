# A3 Ultra 踩球实验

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
