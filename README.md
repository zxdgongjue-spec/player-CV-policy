# Player CV 0.2

离线定位麻将截图底部的可见牌面，包含副露和叠放牌组的可见列。算法根据亮度和列间隙切分，按截图宽度缩放阈值。暂不区分牌种、叠牌数量或牌局状态。深色牌面、遮挡和不同布局需要人工复核。

## Windows PowerShell

使用已安装 NumPy、Pillow、SciPy 的 Python 环境。新环境可运行 `python -m pip install -r requirements.txt`。

单张截图、图片目录或可信的本地 ZIP 均可作为输入。

```powershell
python player_cv.py .\samples
python player_cv.py .\screenshot.png
```

青框是桌面小牌候选，红框是底部可见列。table.json 的 box 使用同一坐标格式，axis 是排列方向，不能判断牌面朝向。候选包含副露和操作提示中的小牌，例如第四张的 9 张提示牌，不能直接用于计算牌局。仅针对横屏轴对齐布局调试。

每次运行覆盖 output 下的 review.html 和 boxes.json。HTML 包含完整截图，请留意隐私。坐标为像素 [左, 上, 右, 下]，不含右、下边界。可用 --output 指定其他目录。

## 回归验证

四张网图单独分发。将 player-samples.zip 放在项目根目录，无需解压。

```powershell
$env:PLAYER_SAMPLES = ".\player-samples.zip"
python -m unittest -v
python player_cv.py $env:PLAYER_SAMPLES
Start-Process .\output\review.html
```

也可以把 224934.webp 至 224937.webp 放在 samples 目录。底部预期依次为 14、13、0、17，小牌候选为 26、55、40、25。第三张额外检查 40 个内部点与候选框一一对应。测试检查数量、边界和水平顺序。未指定样本且 samples 为空时跳过实图测试，仍运行纯色图和模拟牌列测试。四张图参与了阈值调试，结果不代表新界面的识别率。
