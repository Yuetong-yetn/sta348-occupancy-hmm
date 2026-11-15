# Midterm

Section numbers §1–§7 match [midterm_presentation.md](midterm_presentation.md). Speak the English; the Chinese says the same thing. Text in [brackets] is what to show.

---

## §1 Motivation and question (25 s)

[Show §1]

**Say:**
Our project asks: is anyone in the room? Ventilation can save energy when a room is empty, but must keep the air fresh when people are there. Many buildings measure temperature and CO₂, but cannot tell directly whether anyone is present. So we estimate, minute by minute, whether an office is occupied from sensor readings alone. Our core question is: decide right away, or wait a few minutes for more readings?

**中文：** 我们的项目问的是：房间里有人吗？房间没人时通风可以省电，有人时又必须保证空气新鲜。很多建筑测量温度和 CO₂，却无法直接知道有没有人。所以我们只用传感器读数，逐分钟估计办公室是否有人。核心问题是：马上下结论，还是等几分钟、多看几个读数再下结论？

## §2 Data (15 s)

[Show §2 dataset line]

**Say:**
We use the UCI Occupancy Detection dataset: one office in Belgium, February 2015, one reading per minute of temperature, light and CO₂, labelled from time-stamped photos. My partner will explain how we split it.

**中文：** 我们用 UCI 的 Occupancy Detection 数据集：比利时的一间办公室，2015 年 2 月，每分钟一条温度、光照和 CO₂ 读数，标签来自带时间戳的照片。数据怎么切分由合作者稍后介绍。

## §3 Related work (30 s)

[Show §3]

**Say:**
The dataset comes from Candanedo and Feldheim. They compared standard classifiers, such as LDA and random forests, and found light the most useful reading, but they classify each minute from its own readings only. The same group later applied hidden Markov models to a residential building, and our recursions follow Rabiner's HMM tutorial. What we add is memory of earlier minutes, and a measure of how much waiting helps, especially when people arrive or leave.

**中文：** 这个数据集出自 Candanedo 和 Feldheim。他们比较了 LDA、随机森林等常用分类器，发现光照是最有用的读数，但他们每分钟只用当分钟的读数来分类。同一组作者后来把隐马尔可夫模型用在了一栋住宅上，我们的递推则参考 Rabiner 的 HMM 教程。我们新加的是对前几分钟的"记忆"，并衡量等待到底有多大帮助，尤其是在有人到达或离开时。

## §4 Model and methods (50 s)

[Show §4 table]

**Say:**
Our model rests on two ideas. First, rooms rarely change state from one minute to the next, so the hidden state, empty or occupied, follows a two-state Markov chain. Second, given the state, the readings follow a Gaussian distribution, since an occupied room is brighter, warmer and higher in CO₂.
We compare three methods on the same minutes: the current reading only; deciding now, which also uses the previous minute's belief, called filtering; and waiting L minutes, which also uses the next L readings, called fixed-lag smoothing. We score them with the Brier score, the average squared gap between predicted probability and truth.

**中文：** 模型基于两个想法。第一，房间很少一分钟就切换状态，所以隐藏状态（没人或有人）服从两状态马尔可夫链。第二，给定状态，读数服从高斯分布，因为有人时更亮、更暖、CO₂ 更高。我们在相同的分钟上比较三种方法：只看当前读数；马上判断，额外用上一分钟的判断，即滤波；等 L 分钟，再额外用之后 L 个读数，即固定滞后平滑。评分用 Brier 分数，也就是预测概率与真实标签差值平方的平均。

## §5 Theory (40 s)

[Show §5 table]

**Say:**
I derived both recursions. Filtering updates last minute's belief by how well the new reading fits each state. Waiting multiplies that belief by one more factor: how likely the next L readings are under each state. In odds form, waiting multiplies the filtered odds by a look-ahead ratio, which I proved by induction.
To check the code, I listed all 256 hidden paths of an eight-minute example. Our recursion matched to rounding error, and it also reproduces the worked example in the project brief.

**中文：** 我推导了两种递推。滤波是用新读数更符合哪种状态，去更新上一分钟的判断；等待则再乘一个因子：之后 L 个读数在每种状态下出现的可能性。用赔率表示，等待就是把滤波的赔率乘上一个"向前看"的比值，我用归纳法证明了这一点。为了检查代码，我列出一个 8 分钟例子的全部 256 条隐藏路径，我们的递推与之差距只有舍入误差，也复现了项目说明里的算例。

## Hand-off to partner

**Say:**
Now [partner] will explain the data split, how we fitted the model, and the first scores.

**中文：** 下面由【合作者】介绍数据切分、模型拟合和初步分数。

> **【合作者讲】** §2 的时间切分与标准化；模型拟合；§6 验证分数表中的 Brier、准确率、漏报、误报四列。

---

## §6 Results so far (2 min)

[Show §6 fitted transitions and the score table]

**Say:**
Thanks. First, the fitted transitions make the state very persistent: occupied spells average 69 minutes, empty spells about five hours.
Errors cluster at changes. The minutes just after a change are about 3% of the data but carry about a quarter of the squared error. With light, the readings already separate the states well, so memory mainly slows the model at changes. That is why deciding now scores slightly worse here. Across lags, waiting helps up to about five minutes, then levels off.

**中文：** 谢谢。首先，拟合出的转移概率说明状态非常持久：有人平均持续 69 分钟，没人平均约五小时。误差集中在状态变化处：变化后的那些分钟只占数据约 3%，却贡献了约四分之一的平方误差。有光照时，读数本身已能很好地区分两种状态，记忆主要是让模型在变化时反应变慢，所以这里"马上判断"的分数略差。比较不同等待时长，等待在约五分钟内都有帮助，之后不再提升。

[Show arrival figure]

**Say:**
At an arrival, waiting helps. One reading after people arrive, the current reading alone gives 78%, deciding now only 5%, because it remembers the room was empty, and waiting three minutes gives 69%.

**中文：** 有人到达时，等待有帮助。人到达后一个读数，只看当前读数给出 78%，马上判断只有 5%，因为它记得房间刚才是空的；等三分钟则给出 69%。

[Show departure figure]

**Say:**
At a departure, waiting cannot help. People leave and switch off the lights, but CO₂ stays high and falls slowly. All three methods say "occupied" for 52 of the next 53 minutes. Under the Gaussian model, CO₂ that high outweighs the lights being off. And because readings are independent given the state, the model cannot see that CO₂ is falling.

**中文：** 有人离开时，等待帮不上忙。人走了、灯也关了，但 CO₂ 仍然很高、下降很慢。三种方法在之后 53 分钟里有 52 分钟都判断"有人"。在高斯模型下，这么高的 CO₂ 压过了"灯已关"的证据；而且给定状态后读数相互独立，模型看不出 CO₂ 正在下降。

## §7 Next steps (45 s)

[Show §7]

**Say:**
On computation, our main experiment uses temperature and CO₂ only, with lags from zero to ten minutes and full smoothing, on both sensor sets. Around arrivals and departures, we will measure the error rate and the detection delay. We will compare a "switch on fast, switch off slowly" rule with "switch off after k empty minutes in a row", trading off under-ventilated minutes against idle ones. Then we refit on the full training file and report results on the two test files. Optionally, we add the rate of change of CO₂ to address the departure error.
On theory, we will write out all derivations and state the model's limits: geometric stay times, and readings independent given the state.

**中文：** 计算方面，主线实验只用温度和 CO₂，在两组传感器上分别跑等待 0 到 10 分钟和全平滑。针对到达和离开，统计错误率和检测延迟。比较"快开慢关"规则和"连续 k 分钟判断没人才关"的规则，权衡通风不足的分钟数和空转的分钟数。然后用完整训练文件重新拟合，在两个测试文件上给出最终结果。可选：加入 CO₂ 变化速度来改善离开误判。理论方面，写完整所有推导，并说明模型的局限：停留时间服从几何分布，给定状态后读数相互独立。

---

## If the PA asks

| Question | Short answer |
| --- | --- |
| What is new compared with Candanedo and Feldheim? | They classify each minute on its own. We add memory of earlier minutes, and measure how much waiting helps at arrivals and departures. |
| Why does "decide now" score slightly worse? | With light, the readings already separate the states well, so memory mainly slows the model at changes. The temperature + CO₂ comparison is where memory should matter more. |
| Why a Gaussian distribution? | It is the standard simple choice and easy to fit. The departure error shows its weakness: a very high CO₂ reading outweighs everything else. |
| How do you know the code is right? | It matches a full listing of all 256 paths to rounding error, and reproduces the worked example in the project brief (1/3, then 1/7). |
| Why split by time instead of at random? | Neighbouring minutes are nearly identical, so a random split would leak information and make scores look too good. |
