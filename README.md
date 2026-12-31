# Player CV 0.1

离线定位麻将截图底部的可见牌面，包含副露和叠放牌组的可见列。算法根据亮度和列间隙切分，按截图宽度缩放阈值。暂不区分牌种、叠牌数量或牌局状态。深色牌面、遮挡和不同布局需要人工复核。

## Windows PowerShell

使用已安装 NumPy、Pillow、SciPy 的 Python 环境。新环境可运行 `python -m pip install -r requirements.txt`。

单张截图、图片目录或可信的本地 ZIP 均可作为输入。

```powershell
python player_cv.py .\samples
python player_cv.py .\screenshot.png
```

每次运行覆盖 output 下的 review.html 和 boxes.json。HTML 包含完整截图，请留意隐私。坐标为像素 [左, 上, 右, 下]，不含右、下边界。可用 --output 指定其他目录。

## 回归验证

四张网图单独分发。将 Player-CV.zip 放在项目根目录，无需解压。

```powershell
$env:PLAYER_SAMPLES = ".\Player-CV.zip"
python -m unittest -v
python player_cv.py $env:PLAYER_SAMPLES
Start-Process .\output\review.html
```

也可以把 224934.webp 至 224937.webp 放在 samples 目录。预期依次为 14、13、0、17。测试检查数量、边界和水平顺序。未指定样本且 samples 为空时跳过实图测试，仍运行纯色图和模拟牌列测试。四张图参与了阈值调试，结果不代表新界面的识别率。
