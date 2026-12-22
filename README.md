# 达妙六轴机械臂

本仓库提供 MuJoCo 机械臂仿真、CAN 电机调试命令行、Qt 上位机及[达妙官方手册](资料/手册/)。

## MuJoCo 仿真

在 Windows 仓库根目录使用 64 位 Python 3.10 安装依赖。已有 `.venv` 时可跳过创建环境的命令。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install mujoco==3.1.6 numpy==1.26.4 scipy==1.13.1 pyserial==3.5
```

双击根目录的 `启动机械臂孪生.cmd` 进入装配体 5 超声扫查仿真。装配体 4 写字演示、无界面孪生和离线测试也可从主仓库直接运行。

调整断面或扫查起点后，仿真会先检查过渡路径。探头贴近仿体时，规划器沿表面补充中间姿态。播放时还会检查限速、腕部姿态修正和力控后的实际帧。若发生碰撞，模型停在上一帧。蓝色可达区按未加压姿态计算，恒力扫查时其他部件可能更早接触仿体。

```powershell
.\.venv\Scripts\python.exe arm4_panel.py --writing
.\.venv\Scripts\python.exe arm4_fk.py
.\.venv\Scripts\python.exe arm4_twin.py --demo --headless --frames 10
.\.venv\Scripts\python.exe -m unittest discover -v
```

## 项目子模块

SolidWorks 装配图纸、客户资料与项目笔记位于私有的 [`project` 子模块](https://github.com/zxyxm/dm-robo-project)。有访问权限时，在主仓库根目录执行：

```sh
git submodule update --init --recursive
```

仿真所需的模型、网格和算例数据已随主仓库提供，可直接运行。

## 六轴达妙 CAN 调试

在 Windows 仓库根目录中使用 64 位 Python 3.10 或以上版本安装并启动 Qt 上位机。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r dm_motor/requirements.txt
.\.venv\Scripts\python.exe -m dm_motor.gui
```

选择通信接口和通道，核对两组 CAN ID 后点击“连接”。界面显示六轴状态、位置、速度、力矩和温度。确认目标轴显示“失能”，输入相对角度后点击对应行的“相对移动”，或填写六轴偏移后点击“执行六轴相对运动”。六轴联动要求驱动器为 MIT 模式。三种模式都限制单次指令行程为 ±5°，跟踪期间一旦反馈位置相对起点超出 5°，程序就会中止运动并请求失能。反馈采样和通信存在延迟，软件无法保证实际行程绝不越界。

运动和停止确认期间无法打开“内部参数”。点击“停止运动”会请求中止。程序向本次接管的所有轴发送失能指令，清理积压回包，再逐轴查询状态。每轴最多查询三次，必须连续两次读到失能。断开或关闭窗口也会等待失能处理。若提示失能未确认，应通过硬件确认电机状态。

整个 `dm_motor` 目录可以单独复制使用。在其上一级目录中，用 64 位 Python 3.10 或以上版本安装依赖并运行 `python -m dm_motor.gui`。通信、反馈解码及 MIT 控制在 `dm_motor/control.py`，上位机和原有命令行共用该模块。

修改驱动器 ID 时，将 CAN 总线直连目标电机。收到失能反馈后选中对应轴行，点击“设置 ID”，填写命令 CAN ID 和反馈 Master ID 后保存。程序会发送闪存保存指令，通过新地址读回参数和状态，并在读回成功后更新界面映射。若提示写入未确认，先核对驱动器的实际 ID 再重连。

单轴调试区作用于表格中选中的轴。速度上限和加速度用于生成 MIT 位置指令的加减速曲线。按住点动按钮可沿指定方向移动，松开或窗口失焦时请求停止。寸动每次执行所设步长。相对定位以执行时的实际位置为起点，绝对定位使用界面显示的工作坐标。“当前位置置零”读回当前位置作为工作零点，断开连接后清除，驱动器编码器零点保持原值。每次动作的行程上限为 5°。

选择相对或绝对定位，填写目标后可预览指令速度曲线。拖动蓝色拐点，上下调整速度，左右调整加速时间，再点“执行曲线”。短行程会显示三角形曲线。表格中的相对移动与单轴调试区共用速度和加速度设置。曲线显示规划值，实测速度显示在反馈表格中。

单轴控制模式可选 MIT、位置速度或速度。选择后点击“切换驱动器模式”，上位机在失能状态下写入并读回控制模式寄存器，本次切换不发送闪存保存指令。MIT 支持 Kp、Kd 调整及定位。位置速度模式支持定位、寸动和点动，按轨迹发送位置及速度上限。速度模式使用带斜坡的双向按住点动，单次按压有 5° 行程保护。六轴联动使用 MIT。

收到有效反馈后，上位机会自动读取驱动器寄存器。选中轴后点击“内部参数”可查看进度、读回值和无回复项，也可重新读取。型号候选来自实际 PMAX、VMAX、TMAX 与官方 SDK 默认量程的匹配，量程可改写，具体型号以铭牌为准。

`dm_debug.py` 是 Python 3.10+ 命令行入口。J1～J3 为 4340、J4～J5 为 4310、J6 为 3507，编码量程从每台驱动器读取。默认电机 ID 为 0x01～0x06，反馈 Master ID 为 0x11～0x16。逐台配置为唯一 ID 后，可以在界面输入，也可用 `--ids` 和 `--masters` 分别传六个逗号分隔的 ID。使用经典 CAN 标准帧，并保证只有一个程序控制总线。

Windows 达妙 U2CAN 串口版请安装 pyserial，将 COM5 改成实际端口。串口默认 921600，可用 `--baud` 更改；CAN 侧波特率由转接器和驱动器预先配成一致。原生 CAN 使用 python-can，例如 Linux 下已配置的 can0 使用 `--interface socketcan --channel can0`，Windows PEAK 使用 `--interface pcan --channel PCAN_USBBUS1`（需厂商驱动）。

```sh
python -m pip install pyserial
python dm_debug.py --channel COM5 monitor --once
python dm_debug.py --channel COM5 monitor
python dm_debug.py --channel COM5 jog 6 2
python dm_debug.py --channel COM5 move6 1 -1 1 0 0 2
```

monitor 只读，显示位置、速度、估算扭矩、状态码和两路温度，0 表示失能、1 表示使能。运动命令要求所选轴均处于 MIT 模式且失能无故障，以电机当前角度为起点，各轴增量不超过 ±5°。六轴按同一插值进度逐帧发送，受总线延迟影响。每次结束或异常时，程序尝试失能本次接管的电机并读取状态确认。输出的目标和实测角度用于判断跟踪情况。

首次点动请支撑肩肘和末端，确认运动方向与机械限位，并在驱动器预设通信超时保护。低增益点动没有重力补偿，失能后电机会释放；物理断线时软件无法保证失能帧送达。总线角度与 MuJoCo 零点需另行标定。协议依据见[达妙官方 U2CAN Python 例程](https://github.com/dmBots/motor-sdk/tree/main/Python例程/u2can)。

无硬件回归测试：`python -m unittest -v test_dm_debug`。测试覆盖模拟六轴点动，以及发送失败和取消运动后的失能清理。
