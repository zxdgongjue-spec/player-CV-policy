# Player CV 0.6.2

离线定位麻将截图中的手牌、副露候选和桌面明牌，用模板识别 28 种牌面，并按可配置规则检查已确认的手牌。叠牌数量、遮挡和新布局需要人工复核。

## Windows PowerShell

使用已安装 NumPy、Pillow、SciPy 的 Python 环境。新环境可运行 `python -m pip install -r requirements.txt`。

单张截图、图片目录或可信的本地 ZIP 均可作为输入。

```powershell
python player_cv.py .\samples
python player_cv.py .\screenshot.png
```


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

## 0.3 分区复核

打开 review.html，按颜色检查候选框。悬停显示编号和屏幕侧，展开每张图下方的分区牌面查看 64×88 缩略图。原 boxes.json 和 table.json 保留全部原始检测。新增 zones.json 按图片记录 counts 和 tiles，每个候选包含 box、side、kind 和 rotation_ccw。

- hand、meld、draw 依据底部列宽和空隙估计。叠放只计可见列，无法确认碰、杠或实际摸牌动作。
- river 和 edge 分别表示中央与外沿候选。根据排列方向和屏幕位置推断侧别，不能确定玩家身份或出牌顺序。
- prompt 表示下半屏左邻橙色按钮的连续三张小牌。统计桌面时只取 river 和 edge。其他提示样式可能漏掉，红色图案也可能干扰。
- 左右列按屏幕侧逆时针旋转 90 或 270 度，上下排保持原方向。没有识别实际字头或牌种，旋转后可能倒置。

实图回归预期按上、右、下、左统计中央候选。四张分别为 7/6/7/6、13/15/14/13、8/8/8/8、0/0/0/8。第四张还有 8 张上方外沿候选及 9 张提示。

## 0.4 数据集与评估

在项目根目录执行。使用本地可信 ZIP 或图片目录，目录模式只读取第一层。

```powershell
python dataset.py .\player-samples.zip
Start-Process .\output\dataset\label.html
```

标注页可离线使用。选择牌种、误框或不确定后，关闭前导出 labels.json。重新打开后用“恢复标注”按 ID 合并。标签为 1–9m 万、p 筒、s 条，1–7z 东南西北中发白。标签对应裁剪框，不能发现漏检。manifest.json 记录来源、原图像素哈希、分区及裁剪路径。按解码像素去重，默认全为开发集。输出目录旧切片不会自动删除，以当次清单为准。新增独立牌局请用不同 --output 目录，同局连续帧留在同一集合。不要提交私人图片、标签或原始导出包。

检测评估需要另行人工标完整图。truth.json 示例为 {"scene.png":[[10,20,50,80]],"empty.png":[]}，使用原图像素左上右下坐标，覆盖全部可见列及小牌，排除提示。只评估列出的图片，缺预测时报错。运行：

```powershell
python player_cv.py .\samples
python dataset.py .\output\zones.json --truth .\truth.json
```

按 IoU 从高到低贪心一对一匹配，阈值 0.5。输出总体检测精确率、召回率和 TP/FP/FN。分母为零时为 null。此处不评估牌种或区域分类。

外部 YOLO 检测包可用 `python audit_yolo.py .\external.zip` 核查。要求 train、valid 或 test 下有 images 和 labels。输出原始 YAML 文本、各集合图片数、逐类框数、标签缺失或空文件、格式或边界异常行及跨集合完全相同的图片数。不识别近重复、分割多边形或类别语义，请结合样图复核。默认不导入或训练。

## 0.5.1 CPU 模板基线

仅用于原始 Roboflow 4-m6w2y v7 单卷 ZIP。使用 NumPy、Pillow，无需 GPU。每个训练源文件名前缀选取首个版本，排除 UI 和倍数标志。仅覆盖万筒条及红中。按给定框缩放至 16×20，以 RGB 相对亮背景的差值做归一化最近邻匹配。相似度未校准。audit_yolo.py 将多边形单列，classes 统计矩形框。

```powershell
python baseline.py .\roboflow-v7.zip
python external_eval.py .\labels.json
```

默认用 valid，输出 output/baseline/templates.npz 和 valid.json。冻结模型后才用 --split test。第二条命令读取 dataset.py 生成的清单与切片，仅统计已知且模板库支持的标签。匹配使用原图标识和坐标，fallback 是裁剪哈希变化的数量，出现重复位置时报错。该兼容逻辑只用于 external_eval.py。手工标注与训练来源保持独立。此处衡量给定框的分类效果，不能代表整屏检测效果。

## 0.5.2 CPU 对照实验

保留 0.5.1 的基线和输出。使用 dataset.py 生成的 output/dataset/manifest.json 和对应切片。将人工标注 labels.json 放在项目根目录。

```powershell
python compare.py .\roboflow-v7.zip .\labels.json
Start-Process .\output\compare\report.html
```

默认使用 valid 和外部手工标签。--split test 用于冻结参数后复测。--output 可另存，--manifest 可选其他清单。metrics.json 包含拒识前混淆矩阵、各图成绩与错误清单。报告包含私人切片，只保存在本地。

A0 为原始 RGB。A1 去黑边和背景。A2 在 A1 上按图案边界裁剪。A3 使用 A2 图案的梯度方向直方图。A4 对 A2 做四方向匹配。A5 融合 A4 与梯度特征。A6 使用 A5 的五近邻投票，每个模板只保留最佳角度，票数相同取最近者。多方向匹配可能混淆部分牌种。

--threshold 默认 0.75，低于阈值或零相似度时拒识。各特征分布不同，阈值未经校准。原始准确率为全部可评估样本的首选正确率，coverage 为接受比例，accepted_accuracy 只统计接受样本。不支持的牌种、未知牌、误框和未匹配标注不参与。毫秒数为单次批量运行的每张平均墙钟时间，包含特征与分类，不含读图、检测和模板创建。不要将同一开发集上的方案选择成绩视为独立验收结果。

## 0.5.3 整图识别

在项目根目录放置原始 roboflow-v7.zip。直接输入 JPG、PNG、WebP、图片目录或本地可信 ZIP，无需先运行 dataset.py。默认 A5，可选 A0 至 A6。首次从 train 建模板，后续使用 output 下的缓存。更换数据或修改特征后可以删除对应 bank-A5.npz 强制重建。

```powershell
python recognize.py .\player-samples.zip --model A5
Start-Process .\output\recognition.html
```

可用 --train 指定训练 ZIP，--labels 指定人工标注，--output 指定结果目录，--threshold 指定拒识阈值（默认 0.75）。存在 labels.json 时自动复核，不影响分类。未标注截图也可直接识别。HTML 包含完整图像，请勿公开。黄框为拒识，紫框为已接受但标签不支持或不确定的候选，红框为已知类误判。点击筛选按钮只过滤切片。

recognition.json 保留框、候选区域、原始预测 raw、拒识后的 code、相似度和可选真值。summary.correct / eligible 为可匹配且类别受支持的切片首选准确率，不衡量漏检。errors 和 unknown 按 crop_run 子目录保存首选误判、低分切片，两者可能重叠。performance.json 记录模板准备、每图检测与归一化、分类的毫秒数，不含读图、标注比对或输出耗时。默认覆盖报告和 JSON，历史切片目录保留。支持 27 种数牌和红中，其他牌即使得分高也可能误判。

## 0.6 Android 单帧与规则配置

本阶段在电脑运行 Python，Android 真机或模拟器提供横屏画面。没有 APK，不发送触摸操作。需要设备提供已授权的 ADB 和可用的 screencap。未验证其他系统接口。只在自己的可信电脑上授权，截图保存在本地 output/android.png，注意通知等隐私内容。

安装 Android SDK Platform-Tools，开启手机 USB 调试并确认授权，或启动允许 ADB 调试的模拟器。可在 PATH 中放置 adb，或把 --adb-path 指向 adb.exe。以下命令在项目根目录执行，沿用 0.5.3 的训练包。

```powershell
python android_capture.py
python recognize.py --android --rules basic13
Start-Process .\output\recognition.html
Get-Content .\output\state.json -Raw -Encoding UTF8
```

多设备时按实际序列号添加 --serial emulator-5554。也可用 python recognize.py .\game.png --rules basic16 复测。截图失败时不要把旧输出当作新结果。

rules.json 中 basic13 默认四组一对，允许七个不同对子和十三幺。basic16 五组一对。missing_suit 禁字牌、禁吃、和牌至多两门，允许七个不同对子。这些是结构预设，不含计番、起胡限制、财神、花牌、定缺过程或地方玩法结算。手工确认后调用 mahjong.evaluate(hand, melds, profile)，hand 包含摸牌，melds 为已确认的顺子、刻子或杠列表。待摸时计算能组成牌型的牌，不扣牌河可见张数。

state.json 按图片记录未核实的候选手牌、摸牌、副露、外沿牌和四侧牌河。牌河按检测顺序，不能据此恢复出牌过程。analysis.status 为 review 时先检查 issues。没有手牌、张数错误、未知牌或未确认副露都会阻止自动判型。视觉分类仍只支持 28 种牌，其他牌可能被误认。

## 0.6.1 无设备验证

沿用本地 roboflow-v7.zip、labels.json、player-samples.zip。若尚未生成切片，先运行 python dataset.py .\player-samples.zip。然后执行

```powershell
python offline_check.py
python recognize.py .\player-samples.zip --model A7 --margin 0.02 --output .\output\a7
Start-Process .\output\a7\recognition.html
```

offline_check.py 在相同的 A5 训练模板上比较 A5、A7 和分差门槛，不使用手机。output/offline.json 按图片、区域和类别列出已知类首选准确率、接受比例和接受后的准确率。macro_accuracy 对有样本的每个已知牌种等权。other 单列未支持及不确定标签。报告用于开发调参，不是独立验收。

A7 在 A5 全图四向匹配之外，对上下左右各缩进 5% 的牌面再做四向匹配，取最高分。仅对查询做双裁剪，增加计算量。--margin 要求最佳牌种和其他牌种最高分的差值达到门槛，默认 0，A6 投票不支持。模型默认仍为 A5。compare.py 追加 A7 供同源验证。分差和相似度均不是概率。

## 0.6.2 整图定位与多特征识别 A8

使用已有的三个本地文件 player-samples.zip、labels.json、roboflow-v7.zip。Windows PowerShell 可直接运行，无需设备或新增依赖。旧版命令继续默认使用 A5。下面显式选择 A8，阈值是开发阶段的建议值。

```powershell
$env:PLAYER_SAMPLES = ".\player-samples.zip"
python -m unittest -v
python dataset.py .\player-samples.zip
python offline_check.py --output .\output\a8
python recognize.py .\player-samples.zip --model A8 --threshold 0.82 --margin 0.01 --output .\output\a8
Start-Process .\output\a8\recognition.html
python robustness.py .\player-samples.zip --output .\output\a8
python eval_screen.py .\roboflow-v7.zip --split valid --output .\output\a8
```

- A8 对宽度 480 至 1279 像素的横屏图先放大，对偏暗横屏图补偿亮度，输出框映射回原图。若清晰亮边、重复尺寸和候选数量均足够，按独立连通区域切牌，再以较低亮度阈值补齐相近尺寸的牌。证据不足时沿用原切分。新布局仍可能漏牌，尤其是遮挡和叠牌。
- 分类时保留原裁剪并增加去桌布、去阴影后的裁剪，四向比较颜色与梯度方向直方图，同时比较等比例图案。按牌种融合两路最佳分数，权重分别为 0.75 和 0.25。最高分低于 threshold 或前两种牌分差小于 margin 时标为未知。模板由 train 生成，评估标签只用于打分。不同模式首次运行会生成独立缓存。
- offline.json 用同一批牌块比较分类。recognition.html 逐框显示结果，适合人工复核。recognition.json 的 eligible 仅包括已对齐的已知牌，检测漏框不会计入该分母。
- robustness.json 将原图的标注位置映射到缩放、JPEG 压缩、变暗和模糊后的整图。原标注只覆盖已审核候选，不能推断整幅图的真实召回率。扰动版本不能作为新增独立样本。
- screen-valid.json 从 Roboflow v7 的 valid 原始截图评估。要复现 test 结果可将 --split valid 换为 --split test。只使用 28 种牌面的标注，排除按钮等类别。先运行整图识别，再按标注框裁剪并单独分类。已查看过的 test 分数用于回归，继续调参应优先使用 valid，最终验收请保留新牌局。
- 两种整图测试都按交并比从高到低一对一匹配，最低为 0.5。paired/reference 为位置匹配率。correct/eligible 是已知牌中定位正确且首选正确的比例，包含被拒识的首选，漏框算错。accepted_correct/eligible 进一步要求未被拒识。accepted 只数匹配到已知标签且未拒识的框，other_accepted 和 unpaired_accepted 分别记录其余标签及未匹配框中未拒识的数量。oracle_correct/eligible 衡量直接提供标注框时的分类能力。
