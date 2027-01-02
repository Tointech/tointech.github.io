---
title: Figures and Tables
updated: 2027-01-02
order: 5
tags: [research-craft, visualization, writing]
aliases: [Scientific Figures, Data Visualization, Plotting Results]
---
> **Why it matters.** Many readers go to the figures early, and a hurried one may look at nothing else. A good figure lets them check your claim in seconds. A careless one hides a real effect, or shows an effect that is not there. This note collects a small number of rules for avoiding that. Most of them have been tested in experiments with readers, and none of them needs artistic talent.

**Builds on:** [[Experiments and Statistics]] · [[Evaluation Metrics]]<br>**Leads to:** [[Writing a Paper]] · [[Reading Papers]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Start from the question

Before you open a plotting library, write one sentence: *after this figure, the reader should believe that ...*. "Results on the benchmark" is a topic. "Our method needs a quarter of the labels to reach the same accuracy" is a claim, and it already tells you what to draw: accuracy on the vertical axis, the number of labelled examples on the horizontal axis, and one curve per method. The claim is then the horizontal distance between the two curves. If the old method reaches 80% with 4,000 labels and the new one with 1,000, the reader can see the quarter.

The sentence also tells you which comparison must be easy, and the comparison decides the chart. In the table, an interval is a short line that shows how uncertain a value is, and a cut axis is one that does not start at zero. Both are explained further below.

| The reader must compare | Draw | Avoid |
|---|---|---|
| a few methods on one number | dots with intervals, sorted by value | bars from a cut axis, pie charts |
| a trend over training steps, data or model size | lines, few of them, labelled at their ends | twelve lines and a box that lists their names |
| two methods on the same tasks or the same random seeds | one difference per task or seed | two separate groups of dots |
| two numeric quantities | a scatter plot | two y-axes on one plot |
| values over a grid | a heatmap (a grid of coloured cells) that goes from dark to light | 3D surfaces |
| exact values that others will quote | a table | a chart with numbers on every bar |

If you cannot write the sentence, the figure probably belongs in the appendix, or in your own notes.

## Put the comparison on a shared axis

Why dots and bars, and not pies and bubbles? A chart can show a value as a height, a length, an angle or an area, and people read some of these much more accurately than others. In 1984 Cleveland and McGill showed people simple charts with two marked values and asked what percentage the smaller was of the larger. If the values were 30 and 50, for example, the right answer was 60%, and somebody who said 56% missed by 4 points. Heer and Bostock (2010) repeated the experiment online and added more chart types. Figure 1 shows their results.

<figure class="nb-fig">
<svg viewBox="0 0 620 322" width="620" role="img" aria-label="Dot plot of mean log error with 95% intervals for nine ways of showing two numbers. Position judgements are most accurate, then length and angle, then area">
<line class="grid" x1="270.0" y1="30.0" x2="270.0" y2="276.0"/>
<text class="ts tc" x="270.0" y="291.0">1</text>
<line class="grid" x1="335.0" y1="30.0" x2="335.0" y2="276.0"/>
<text class="ts tc" x="335.0" y="291.0">1.5</text>
<line class="grid" x1="400.0" y1="30.0" x2="400.0" y2="276.0"/>
<text class="ts tc" x="400.0" y="291.0">2</text>
<line class="grid" x1="465.0" y1="30.0" x2="465.0" y2="276.0"/>
<text class="ts tc" x="465.0" y="291.0">2.5</text>
<line class="grid" x1="530.0" y1="30.0" x2="530.0" y2="276.0"/>
<text class="ts tc" x="530.0" y="291.0">3</text>
<line class="ax" x1="270.0" y1="276.0" x2="530.0" y2="276.0"/>
<text class="t tc" x="400.0" y="310.0">mean log error (left is better)</text>
<text class="ts" x="618.0" y="22.0" text-anchor="end">typical miss</text>
<text class="tb" x="4.0" y="48.0">position</text>
<text class="t" x="248.0" y="48.0" text-anchor="end">bars side by side</text>
<line class="c1" x1="269.2" y1="44.0" x2="335.0" y2="44.0"/>
<circle class="f1" cx="302.0" cy="44.0" r="4.5"/>
<text class="t" x="618.0" y="48.0" text-anchor="end">2.2 points</text>
<text class="t" x="248.0" y="75.0" text-anchor="end">stacked bars, bottom segments</text>
<line class="c1" x1="299.1" y1="71.0" x2="344.2" y2="71.0"/>
<circle class="f1" cx="321.6" cy="71.0" r="4.5"/>
<text class="t" x="618.0" y="75.0" text-anchor="end">2.5 points</text>
<text class="t" x="248.0" y="102.0" text-anchor="end">bars far apart</text>
<line class="c1" x1="310.5" y1="98.0" x2="376.3" y2="98.0"/>
<circle class="f1" cx="343.2" cy="98.0" r="4.5"/>
<text class="t" x="618.0" y="102.0" text-anchor="end">2.8 points</text>
<text class="tb" x="4.0" y="129.0">length</text>
<text class="t" x="248.0" y="129.0" text-anchor="end">segments in two stacks</text>
<line class="c2" x1="368.7" y1="125.0" x2="426.3" y2="125.0"/>
<circle class="f2" cx="397.6" cy="125.0" r="4.5"/>
<text class="t" x="618.0" y="129.0" text-anchor="end">3.8 points</text>
<text class="t" x="248.0" y="156.0" text-anchor="end">segments in one stack</text>
<line class="c2" x1="401.5" y1="152.0" x2="463.0" y2="152.0"/>
<circle class="f2" cx="432.0" cy="152.0" r="4.5"/>
<text class="t" x="618.0" y="156.0" text-anchor="end">4.6 points</text>
<text class="tb" x="4.0" y="183.0">angle</text>
<text class="t" x="248.0" y="183.0" text-anchor="end">pie slices</text>
<line class="c3" x1="406.1" y1="179.0" x2="442.6" y2="179.0"/>
<circle class="f3" cx="424.5" cy="179.0" r="4.5"/>
<text class="t" x="618.0" y="183.0" text-anchor="end">4.4 points</text>
<text class="tb" x="4.0" y="210.0">area</text>
<text class="t" x="248.0" y="210.0" text-anchor="end">bubbles</text>
<line class="c3" x1="452.8" y1="206.0" x2="512.9" y2="206.0"/>
<circle class="f3" cx="482.7" cy="206.0" r="4.5"/>
<text class="t" x="618.0" y="210.0" text-anchor="end">6.1 points</text>
<text class="t" x="248.0" y="237.0" text-anchor="end">rectangles</text>
<line class="c3" x1="441.3" y1="233.0" x2="486.6" y2="233.0"/>
<circle class="f3" cx="463.8" cy="233.0" r="4.5"/>
<text class="t" x="618.0" y="237.0" text-anchor="end">5.5 points</text>
<text class="t" x="248.0" y="264.0" text-anchor="end">treemap cells</text>
<line class="c3" x1="457.4" y1="260.0" x2="497.8" y2="260.0"/>
<circle class="f3" cx="477.5" cy="260.0" r="4.5"/>
<text class="t" x="618.0" y="264.0" text-anchor="end">5.9 points</text>
</svg>
<figcaption>Figure 1. How well people judge the ratio of two values, by chart type, with 95% intervals. The axis shows log<sub>2</sub>(|judged − true| + 1/8), where the difference is in percentage points, so that a few very large misses do not dominate the mean. A miss of 2 points, for example, becomes log<sub>2</sub>(2.125) ≈ 1.1. The right column turns each mean back into points. Heights that start from the same line (blue) are read best, lengths that start at different places (orange) and angles worse, and areas worst.
<span class="nb-credit">Data: Heer and Bostock (2010), <a href="https://homes.cs.washington.edu/~jheer/files/2010-MTurk-CHI.pdf">Crowdsourcing Graphical Perception</a>, Fig. 4, read from the vector graphic. Figure drawn for this notebook.</span></figcaption>
</figure>

The typical miss grows from about 2 points for bars side by side to about 6 for bubbles. This gives a rule: **give the most important comparison a position on a common axis, and put the things to compare next to each other.** Colour, size and shape can carry the less important information. The same results explain why stacked bars are hard to read. Only the bottom segments all start from the same line. Every other segment starts at a different height, so its length has to be judged alone.

These are averages over many people, and single readers differ. In a later study, 20 to 25% of people did consistently better with a chart other than bars (Davis et al., 2022).

## Choose an axis that does not exaggerate

A bar shows a value by its length, so the length must start at zero. If the axis starts higher, the picture is wrong even though every label is correct: on an axis from 80, a bar for 90 is twice as long as a bar for 85. In five experiments by Yang et al. (2021), 83.5% of participants judged differences as larger when the bars started above zero. Warning them about the axis just before weakened the effect but did not remove it.

Starting at zero is not a rule for every chart, though. Going from 84.4% to 85.2% accuracy can matter, and on an axis from 0 to 100 it is invisible. In that case use something other than a bar. A dot or a line shows a position, not a length, so its axis may start near the data. Even then a tight axis makes a small difference look big (Correll et al., 2020), so give the reader something to compare it with: show in the same plot how much the results vary from run to run. Figure 2 does this for three invented methods: baseline A with a mean accuracy of 84.4%, baseline B with 84.8%, and "ours" with 85.2%.

<figure class="nb-fig">
<svg viewBox="0 0 640 300" width="640" role="img" aria-label="Left: three bars on an axis that starts at 84, where the bar of our method looks three times as tall as that of the baseline. Right: the same results as five dots per method with mean and interval, and the per-seed differences to the baseline, whose interval excludes zero">
<text class="tb" x="4.0" y="16.0">before</text>
<text class="tb" x="290.0" y="16.0">after</text>
<line class="grid" x1="44.0" y1="262.0" x2="230.0" y2="262.0"/>
<text class="ts" x="38.0" y="266.0" text-anchor="end">84</text>
<line class="grid" x1="44.0" y1="193.0" x2="230.0" y2="193.0"/>
<text class="ts" x="38.0" y="197.0" text-anchor="end">84.5</text>
<line class="grid" x1="44.0" y1="124.0" x2="230.0" y2="124.0"/>
<text class="ts" x="38.0" y="128.0" text-anchor="end">85</text>
<line class="grid" x1="44.0" y1="55.0" x2="230.0" y2="55.0"/>
<text class="ts" x="38.0" y="59.0" text-anchor="end">85.5</text>
<rect class="f1" x="58.0" y="206.8" width="42.0" height="55.2" fill-opacity="0.75"/>
<text class="ts tc" x="79.0" y="278.0">baseline A</text>
<rect class="f1" x="116.0" y="151.6" width="42.0" height="110.4" fill-opacity="0.75"/>
<text class="ts tc" x="137.0" y="278.0">baseline B</text>
<rect class="f2" x="174.0" y="96.4" width="42.0" height="165.6" fill-opacity="0.75"/>
<text class="ts tc" x="195.0" y="278.0">ours</text>
<line class="ax" x1="44.0" y1="262.0" x2="230.0" y2="262.0"/>
<text class="ts" x="4.0" y="36.0">accuracy (%)</text>
<line class="grid" x1="380.0" y1="30.0" x2="380.0" y2="142.0"/>
<text class="ts tc" x="380.0" y="157.0">83.5</text>
<line class="grid" x1="426.0" y1="30.0" x2="426.0" y2="142.0"/>
<text class="ts tc" x="426.0" y="157.0">84</text>
<line class="grid" x1="472.0" y1="30.0" x2="472.0" y2="142.0"/>
<text class="ts tc" x="472.0" y="157.0">84.5</text>
<line class="grid" x1="518.0" y1="30.0" x2="518.0" y2="142.0"/>
<text class="ts tc" x="518.0" y="157.0">85</text>
<line class="grid" x1="564.0" y1="30.0" x2="564.0" y2="142.0"/>
<text class="ts tc" x="564.0" y="157.0">85.5</text>
<line class="grid" x1="610.0" y1="30.0" x2="610.0" y2="142.0"/>
<text class="ts tc" x="610.0" y="157.0">86</text>
<line class="ax" x1="380.0" y1="142.0" x2="610.0" y2="142.0"/>
<text class="ts tc" x="495.0" y="173.0">accuracy (%)</text>
<text class="t" x="366.0" y="54.0" text-anchor="end">baseline A</text>
<circle class="f1" cx="435.2" cy="41.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="481.2" cy="41.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="416.8" cy="41.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="518.0" cy="41.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="462.8" cy="41.0" r="3.2" fill-opacity="0.55"/>
<line class="c1" x1="413.7" y1="55.0" x2="511.9" y2="55.0"/>
<circle class="f1" cx="462.8" cy="55.0" r="4.5"/>
<text class="t" x="366.0" y="90.0" text-anchor="end">baseline B</text>
<circle class="f1" cx="481.2" cy="77.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="545.6" cy="77.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="444.4" cy="77.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="527.2" cy="77.0" r="3.2" fill-opacity="0.55"/>
<circle class="f1" cx="499.6" cy="77.0" r="3.2" fill-opacity="0.55"/>
<line class="c1" x1="450.5" y1="91.0" x2="548.7" y2="91.0"/>
<circle class="f1" cx="499.6" cy="91.0" r="4.5"/>
<text class="t" x="366.0" y="126.0" text-anchor="end">ours</text>
<circle class="f2" cx="518.0" cy="113.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="600.8" cy="113.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="453.6" cy="113.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="564.0" cy="113.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="545.6" cy="113.0" r="3.2" fill-opacity="0.55"/>
<line class="c2" x1="467.9" y1="127.0" x2="604.9" y2="127.0"/>
<circle class="f2" cx="536.4" cy="127.0" r="4.5"/>
<text class="t" x="366.0" y="226.0" text-anchor="end">ours − A</text>
<text class="ts" x="366.0" y="241.0" text-anchor="end">same seed</text>
<line class="grid" x1="380.0" y1="204.0" x2="380.0" y2="258.0"/>
<text class="ts tc" x="380.0" y="273.0">−0.5</text>
<line class="cm dash" x1="437.5" y1="204.0" x2="437.5" y2="258.0"/>
<text class="ts tc" x="437.5" y="273.0">0</text>
<line class="grid" x1="495.0" y1="204.0" x2="495.0" y2="258.0"/>
<text class="ts tc" x="495.0" y="273.0">0.5</text>
<line class="grid" x1="552.5" y1="204.0" x2="552.5" y2="258.0"/>
<text class="ts tc" x="552.5" y="273.0">1</text>
<line class="grid" x1="610.0" y1="204.0" x2="610.0" y2="258.0"/>
<text class="ts tc" x="610.0" y="273.0">1.5</text>
<line class="ax" x1="380.0" y1="258.0" x2="610.0" y2="258.0"/>
<text class="ts tc" x="495.0" y="290.0">difference (points)</text>
<circle class="f2" cx="483.5" cy="220.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="495.0" cy="220.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="541.0" cy="220.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="541.0" cy="212.0" r="3.2" fill-opacity="0.55"/>
<circle class="f2" cx="587.0" cy="220.0" r="3.2" fill-opacity="0.55"/>
<line class="c2" x1="478.0" y1="236.0" x2="581.0" y2="236.0"/>
<circle class="f2" cx="529.5" cy="236.0" r="4.5"/>
</svg>
<figcaption>Figure 2. The same invented results drawn twice, five training seeds (runs that differ only by chance) per method. Before: bars from 84, so the bar of "ours" has height 85.2 − 84 = 1.2 and that of baseline A only 0.4. "Ours" looks three times as good, and nothing shows how much the runs vary. After: one small dot per seed, the mean and its 95% interval. The lower plot subtracts the two methods seed by seed, which is the comparison the claim is about (computed).</figcaption>
</figure>

**Log scales** are for ratios. On a log axis equal steps mean equal multiplications: from 1 to 10 is as far as from 10 to 100. Use one when the values run from, say, 10 to 1,000,000, or when your claim is about multiplying, such as "with ten times more data". Log scales also make one common pattern easy to see. Suppose the error halves every time the data grow fourfold: 8% with 1,000 examples, 4% with 4,000, 2% with 16,000. This is a **power law**, $$y = a x^{-b}$$, where $$x$$ is the amount of data, $$y$$ the error, $$a$$ a constant, and $$b$$ says how fast the error falls. Here $$b = 0.5$$, because $$4^{-0.5} = 1/2$$. If both axes are on a log scale, a power law becomes a straight line,

$$
\log y = \log a - b \log x ,
$$

and its slope is $$-b$$, here −0.5. Say "log scale" on the axis, and never draw bars on one. Dividing by ten again and again never reaches zero, so a log axis has no zero, and the place where the bar starts is arbitrary.

## Show the noise

A mean alone does not tell the reader whether another run would give the same result. With 3 to 10 runs there is a simple way to show it: **draw every run as a dot**, then add the mean and an interval. The dots also show what a mean and a bar hide. Weissgerber et al. (2015) show four datasets, one symmetric, one with an outlier (a single value far from the rest), one with two clusters and one with unequal group sizes, that all give nearly the same bar chart.

### Say what the error bar is

An error bar can mean at least three things, and they differ in length. Take the five accuracies of baseline A in Figure 2: 84.1, 84.6, 83.9, 85.0 and 84.4, with mean 84.4.

- **Standard deviation**, 0.43: how far single runs typically lie from the mean. The distances from 84.4 are −0.3, 0.2, −0.5, 0.6 and 0. Square them, add them up (0.74), divide by the number of runs minus one (4), and take the square root: $$\sqrt{0.74/4} = 0.43$$. More runs do not make it smaller, because single runs keep varying as before.
- **Standard error**, $$0.43 / \sqrt 5 = 0.19$$: how uncertain the mean of the 5 runs is. It shrinks as you add runs.
- **95% confidence interval**, $$84.4 \pm 2.78 \times 0.19 = 84.4 \pm 0.53$$: a range for the true mean, the value you would get from a very large number of runs. Ranges computed in this way contain the true mean in 95% of experiments. The factor 2.78 comes from a table of the t-distribution for five runs. For three runs it is 4.30, because so few runs also give a poor estimate of the spread.

So the bar can be 0.19, 0.43 or 0.53 long on each side for the same five runs, and the standard error always looks best. A reader who is not told which one it is cannot use it. Put it in the caption: what the bar is, over how many runs, and what varied between the runs (seed, data split, or both). The NeurIPS paper checklist asks for the same information.

### Do not judge by overlap

It is tempting to say "the error bars overlap, so there is no difference". That is wrong, and a calculation shows why. Take two methods whose runs have nothing to do with each other. Both means come from many runs and have a standard error of 0.2, and their 95% intervals just touch:

1. With many runs the factor for a 95% interval is 1.96 instead of 2.78. Each interval therefore reaches $$1.96 \times 0.2 = 0.392$$ to either side of its mean. The intervals touch, so the means are $$2 \times 0.392 = 0.784$$ apart.
2. The difference of the two means has its own standard error. Variances of independent values add, so it is $$\sqrt{0.2^2 + 0.2^2} = \sqrt 2 \times 0.2 = 0.283$$. This is less than $$0.2 + 0.2 = 0.4$$, which is what you use without noticing when you put one error bar next to the other.
3. The gap is therefore $$0.784 / 0.283 = 2.77$$ standard errors of the difference. If the two methods were really equally good, a gap this large would appear in only about 0.6% of experiments. This is the p-value, $$p \approx 0.006$$, and it is far below the usual limit of 0.05.

The result is the same for any standard error, as long as both means have the same one. So intervals can overlap a little and the difference can still be clear.

It is clearer to plot the difference itself. In Figure 2 the intervals of A and "ours" overlap. But both methods used the same five seeds, so you can subtract them seed by seed. The differences are 0.9, 1.3, 0.4, 0.5 and 0.9, with mean 0.8 and standard deviation 0.36. The 95% interval follows as before: $$0.8 \pm 2.78 \times 0.36/\sqrt 5 = 0.8 \pm 0.45$$, so from 0.35 to 1.25. Zero, which would mean "no difference", is not in it. Subtracting helps because a seed that is lucky for one method is often lucky for the other too, and that shared luck cancels. [[Experiments and Statistics]] explains this, and what to do with many tasks or few runs.

## Smoothing learning curves

The training loss jumps up and down from step to step, because each step uses a different small batch of data. Plotting tools therefore draw a smoothed curve, usually an **exponential moving average** (EMA). At each step, the smoothed value $$s_t$$ is a mix of the previous smoothed value $$s_{t-1}$$ and the new raw value $$y_t$$. The number $$\beta$$, between 0 and 1, says how much of the old value to keep:

$$
s_t = \beta\, s_{t-1} + (1 - \beta)\, y_t
$$

For example, let $$\beta = 0.9$$ and let the smoothed loss be 2.0. If the next raw loss jumps to 3.0, the smoothed loss moves only to $$0.9 \times 2.0 + 0.1 \times 3.0 = 2.1$$. In TensorBoard, a common tool for watching training, the smoothing slider sets $$\beta$$. It starts from $$s_0 = 0$$, which makes the first values too small: with a first loss of 2.0 and $$\beta = 0.9$$, $$s_1$$ is only $$0.1 \times 2.0 = 0.2$$. To correct this, it divides $$s_t$$ by $$1 - \beta^t$$, where $$t$$ is the number of the step. At step 1 that is $$0.2 / (1 - 0.9) = 2.0$$, the right value. At later steps the divisor is close to 1 and changes little.

A larger $$\beta$$ gives a calmer curve, but the curve also reacts later. Both effects can be computed:

- If the jumps at different steps have nothing to do with each other, smoothing multiplies their standard deviation by $$\sqrt{(1-\beta)/(1+\beta)}$$. For $$\beta = 0.9$$ this is $$\sqrt{0.1/1.9} = 0.23$$, so 23% of the noise is left.
- If the loss falls by the same amount in every step, the smoothed curve shows each value $$\beta / (1 - \beta)$$ steps too late. For $$\beta = 0.9$$ this is $$0.9/0.1 = 9$$ steps.

| $$\beta$$ | noise left | delay |
|---|---|---|
| 0.6 | 50% | 1.5 steps |
| 0.9 | 23% | 9 steps |
| 0.99 | 7% | 99 steps |

Heavy smoothing therefore also changes what the curve shows. Events appear later than they happened, and short ones almost disappear, as Figure 3 shows.

<figure class="nb-fig">
<svg viewBox="0 0 640 262" width="640" role="img" aria-label="Training loss over 1000 steps drawn twice. Left: only a heavily smoothed curve, where a loss spike at step 600 is a small late bump. Right: the raw values in the background with a lightly smoothed curve, where the spike is clear">
<text class="tb" x="4.0" y="16.0">before: only the smoothed curve</text>
<line class="grid" x1="44.0" y1="214.0" x2="304.0" y2="214.0"/>
<text class="ts" x="38.0" y="218.0" text-anchor="end">0</text>
<line class="grid" x1="44.0" y1="148.0" x2="304.0" y2="148.0"/>
<text class="ts" x="38.0" y="152.0" text-anchor="end">1</text>
<line class="grid" x1="44.0" y1="82.0" x2="304.0" y2="82.0"/>
<text class="ts" x="38.0" y="86.0" text-anchor="end">2</text>
<text class="ts tc" x="44.0" y="229.0">0</text>
<text class="ts tc" x="96.0" y="229.0">200</text>
<text class="ts tc" x="148.0" y="229.0">400</text>
<text class="ts tc" x="200.0" y="229.0">600</text>
<text class="ts tc" x="252.0" y="229.0">800</text>
<text class="ts tc" x="304.0" y="229.0">1000</text>
<line class="ax" x1="44.0" y1="214.0" x2="304.0" y2="214.0"/>
<text class="ts tc" x="174.0" y="246.0">training step</text>
<text class="ts" x="4.0" y="36.0">loss</text>
<path class="c1 thick" d="M44.3,25.9 L46.3,60.4 L48.4,60.9 L50.5,63.3 L52.6,66.3 L54.7,71.3 L56.7,74.8 L58.8,78.5 L60.9,83.4 L63.0,87.0 L65.1,90.6 L67.1,93.6 L69.2,97.7 L71.3,100.5 L73.4,103.0 L75.5,106.5 L77.5,108.9 L79.6,111.7 L81.7,114.5 L83.8,117.3 L85.9,120.5 L87.9,122.9 L90.0,125.0 L92.1,126.8 L94.2,129.1 L96.3,131.3 L98.3,133.8 L100.4,136.0 L102.5,138.3 L104.6,140.8 L106.7,142.8 L108.7,144.4 L110.8,145.8 L112.9,147.4 L115.0,148.6 L117.1,149.9 L119.1,151.3 L121.2,152.6 L123.3,154.5 L125.4,155.9 L127.5,157.2 L129.5,158.8 L131.6,159.6 L133.7,160.9 L135.8,161.8 L137.9,162.6 L139.9,163.8 L142.0,164.7 L144.1,165.3 L146.2,166.0 L148.3,166.9 L150.3,167.2 L152.4,167.7 L154.5,168.2 L156.6,168.8 L158.7,169.8 L160.7,170.6 L162.8,171.1 L164.9,171.4 L167.0,171.8 L169.1,172.5 L171.1,173.2 L173.2,173.1 L175.3,173.3 L177.4,173.6 L179.5,174.0 L181.5,174.3 L183.6,174.8 L185.7,175.0 L187.8,175.3 L189.9,175.5 L191.9,176.2 L194.0,176.5 L196.1,176.5 L198.2,176.7 L200.3,174.5 L202.3,169.1 L204.4,166.8 L206.5,166.2 L208.6,166.4 L210.7,166.9 L212.7,167.8 L214.8,169.0 L216.9,169.9 L219.0,170.5 L221.1,170.7 L223.1,171.4 L225.2,172.1 L227.3,172.7 L229.4,173.6 L231.5,174.2 L233.5,174.9 L235.6,175.4 L237.7,175.9 L239.8,176.5 L241.9,176.8 L243.9,177.1 L246.0,177.5 L248.1,177.9 L250.2,178.1 L252.3,178.8 L254.3,178.8 L256.4,179.1 L258.5,178.7 L260.6,179.2 L262.7,179.7 L264.7,179.5 L266.8,179.8 L268.9,180.0 L271.0,180.1 L273.1,180.2 L275.1,180.6 L277.2,180.4 L279.3,180.2 L281.4,180.4 L283.5,180.2 L285.5,180.6 L287.6,180.7 L289.7,180.3 L291.8,180.2 L293.9,180.3 L295.9,180.0 L298.0,179.9 L300.1,179.9 L302.2,180.1"/>
<text class="t" x="164.0" y="120.0">EMA, β = 0.99</text>
<text class="tb" x="324.0" y="16.0">after: raw values and light smoothing</text>
<line class="grid" x1="364.0" y1="214.0" x2="624.0" y2="214.0"/>
<text class="ts" x="358.0" y="218.0" text-anchor="end">0</text>
<line class="grid" x1="364.0" y1="148.0" x2="624.0" y2="148.0"/>
<text class="ts" x="358.0" y="152.0" text-anchor="end">1</text>
<line class="grid" x1="364.0" y1="82.0" x2="624.0" y2="82.0"/>
<text class="ts" x="358.0" y="86.0" text-anchor="end">2</text>
<text class="ts tc" x="364.0" y="229.0">0</text>
<text class="ts tc" x="416.0" y="229.0">200</text>
<text class="ts tc" x="468.0" y="229.0">400</text>
<text class="ts tc" x="520.0" y="229.0">600</text>
<text class="ts tc" x="572.0" y="229.0">800</text>
<text class="ts tc" x="624.0" y="229.0">1000</text>
<line class="ax" x1="364.0" y1="214.0" x2="624.0" y2="214.0"/>
<text class="ts tc" x="494.0" y="246.0">training step</text>
<text class="ts" x="324.0" y="36.0">loss</text>
<path class="c1 thin" d="M364.5,81.4 L365.0,60.0 L365.6,58.0 L366.1,60.2 L366.6,20.7 L367.1,65.7 L367.6,71.3 L368.2,70.0 L368.7,70.1 L369.2,71.6 L369.7,53.4 L370.2,78.7 L370.8,68.6 L371.3,79.5 L371.8,66.8 L372.3,83.2 L372.8,75.0 L373.4,75.7 L373.9,73.4 L374.4,105.0 L374.9,80.2 L375.4,101.5 L376.0,91.6 L376.5,84.3 L377.0,81.7 L377.5,105.6 L378.0,90.5 L378.6,106.8 L379.1,126.7 L379.6,95.6 L380.1,101.6 L380.6,95.4 L381.2,114.7 L381.7,93.7 L382.2,112.7 L382.7,115.1 L383.2,122.4 L383.8,122.1 L384.3,112.3 L384.8,131.4 L385.3,106.4 L385.8,103.5 L386.4,123.2 L386.9,126.0 L387.4,133.9 L387.9,123.0 L388.4,114.7 L389.0,139.6 L389.5,110.1 L390.0,121.4 L390.5,121.6 L391.0,117.1 L391.6,125.1 L392.1,121.8 L392.6,102.2 L393.1,113.9 L393.6,133.4 L394.2,125.4 L394.7,119.7 L395.2,145.6 L395.7,141.3 L396.2,127.6 L396.8,136.8 L397.3,134.0 L397.8,128.9 L398.3,147.8 L398.8,145.9 L399.4,132.0 L399.9,143.7 L400.4,146.8 L400.9,135.8 L401.4,143.7 L402.0,153.4 L402.5,137.4 L403.0,143.1 L403.5,142.7 L404.0,159.3 L404.6,143.9 L405.1,150.2 L405.6,149.4 L406.1,150.7 L406.6,139.5 L407.2,131.5 L407.7,140.2 L408.2,147.7 L408.7,139.1 L409.2,148.6 L409.8,153.3 L410.3,143.4 L410.8,131.0 L411.3,131.3 L411.8,156.2 L412.4,146.0 L412.9,149.9 L413.4,138.6 L413.9,144.5 L414.4,163.8 L415.0,166.4 L415.5,146.0 L416.0,150.2 L416.5,154.0 L417.0,159.5 L417.6,150.2 L418.1,151.6 L418.6,147.6 L419.1,166.1 L419.6,164.0 L420.2,158.8 L420.7,161.3 L421.2,161.6 L421.7,161.7 L422.2,150.3 L422.8,178.9 L423.3,162.4 L423.8,156.7 L424.3,178.1 L424.8,163.6 L425.4,173.8 L425.9,156.1 L426.4,169.1 L426.9,168.6 L427.4,161.8 L428.0,171.2 L428.5,143.5 L429.0,163.4 L429.5,165.2 L430.0,169.9 L430.6,163.9 L431.1,176.2 L431.6,167.0 L432.1,174.5 L432.6,161.3 L433.2,159.9 L433.7,160.5 L434.2,159.6 L434.7,168.2 L435.2,156.1 L435.8,170.9 L436.3,151.1 L436.8,169.0 L437.3,157.5 L437.8,165.4 L438.4,176.0 L438.9,164.3 L439.4,167.4 L439.9,174.4 L440.4,177.5 L441.0,170.5 L441.5,169.6 L442.0,175.2 L442.5,180.5 L443.0,167.3 L443.6,185.6 L444.1,163.3 L444.6,162.8 L445.1,170.9 L445.6,182.7 L446.2,163.8 L446.7,166.9 L447.2,169.2 L447.7,174.8 L448.2,185.8 L448.8,181.9 L449.3,166.6 L449.8,147.3 L450.3,178.2 L450.8,169.7 L451.4,163.4 L451.9,199.6 L452.4,178.6 L452.9,179.0 L453.4,160.1 L454.0,171.9 L454.5,172.8 L455.0,173.0 L455.5,180.9 L456.0,169.1 L456.6,177.1 L457.1,168.0 L457.6,171.9 L458.1,164.5 L458.6,175.4 L459.2,182.4 L459.7,180.7 L460.2,185.4 L460.7,173.5 L461.2,169.5 L461.8,168.8 L462.3,160.5 L462.8,176.4 L463.3,177.6 L463.8,177.9 L464.4,170.8 L464.9,168.9 L465.4,192.1 L465.9,169.3 L466.4,171.3 L467.0,179.4 L467.5,164.7 L468.0,180.5 L468.5,177.7 L469.0,172.5 L469.6,164.5 L470.1,168.3 L470.6,166.9 L471.1,170.2 L471.6,164.2 L472.2,159.8 L472.7,171.0 L473.2,179.9 L473.7,170.8 L474.2,181.7 L474.8,168.7 L475.3,176.4 L475.8,175.7 L476.3,186.2 L476.8,176.4 L477.4,182.4 L477.9,173.5 L478.4,170.9 L478.9,173.1 L479.4,188.4 L480.0,181.2 L480.5,181.6 L481.0,178.3 L481.5,169.2 L482.0,181.9 L482.6,168.3 L483.1,167.4 L483.6,179.4 L484.1,181.5 L484.6,172.2 L485.2,179.0 L485.7,163.9 L486.2,179.2 L486.7,197.3 L487.2,178.5 L487.8,172.0 L488.3,180.3 L488.8,188.9 L489.3,169.9 L489.8,190.3 L490.4,179.0 L490.9,181.2 L491.4,180.0 L491.9,175.6 L492.4,167.5 L493.0,170.0 L493.5,173.1 L494.0,171.9 L494.5,165.6 L495.0,174.7 L495.6,165.2 L496.1,181.3 L496.6,182.7 L497.1,179.2 L497.6,163.4 L498.2,178.9 L498.7,173.7 L499.2,185.0 L499.7,174.8 L500.2,183.4 L500.8,175.2 L501.3,176.7 L501.8,175.8 L502.3,182.0 L502.8,177.0 L503.4,189.4 L503.9,165.7 L504.4,176.3 L504.9,173.1 L505.4,166.4 L506.0,169.3 L506.5,182.8 L507.0,172.3 L507.5,182.7 L508.0,193.7 L508.6,175.0 L509.1,170.2 L509.6,180.4 L510.1,171.8 L510.6,207.0 L511.2,171.2 L511.7,181.6 L512.2,187.1 L512.7,173.4 L513.2,176.7 L513.8,175.7 L514.3,169.3 L514.8,186.0 L515.3,183.4 L515.8,171.4 L516.4,186.4 L516.9,169.7 L517.4,171.2 L517.9,173.8 L518.4,173.8 L519.0,188.1 L519.5,180.0 L520.0,51.3 L520.5,85.3 L521.0,97.5 L521.6,114.7 L522.1,116.8 L522.6,139.3 L523.1,130.9 L523.6,133.6 L524.2,146.2 L524.7,134.2 L525.2,165.1 L525.7,162.5 L526.2,183.3 L526.8,171.8 L527.3,169.9 L527.8,172.9 L528.3,167.8 L528.8,175.9 L529.4,172.3 L529.9,163.0 L530.4,167.9 L530.9,173.1 L531.4,184.1 L532.0,176.3 L532.5,181.8 L533.0,189.9 L533.5,180.1 L534.0,184.8 L534.6,180.4 L535.1,166.1 L535.6,169.7 L536.1,183.9 L536.6,182.7 L537.2,184.7 L537.7,167.0 L538.2,187.1 L538.7,186.6 L539.2,181.2 L539.8,159.6 L540.3,161.6 L540.8,183.0 L541.3,166.5 L541.8,179.8 L542.4,182.1 L542.9,181.2 L543.4,191.8 L543.9,174.1 L544.4,178.5 L545.0,166.4 L545.5,181.7 L546.0,198.0 L546.5,181.7 L547.0,169.8 L547.6,195.3 L548.1,179.0 L548.6,190.9 L549.1,176.2 L549.6,180.8 L550.2,166.4 L550.7,183.6 L551.2,181.9 L551.7,190.1 L552.2,191.1 L552.8,179.6 L553.3,173.6 L553.8,186.2 L554.3,184.0 L554.8,173.3 L555.4,185.1 L555.9,183.6 L556.4,182.5 L556.9,181.5 L557.4,173.8 L558.0,180.7 L558.5,189.5 L559.0,193.4 L559.5,192.7 L560.0,185.1 L560.6,168.1 L561.1,175.5 L561.6,182.7 L562.1,195.2 L562.6,167.7 L563.2,185.1 L563.7,184.2 L564.2,190.5 L564.7,182.8 L565.2,182.4 L565.8,185.6 L566.3,194.5 L566.8,175.2 L567.3,176.0 L567.8,194.4 L568.4,172.1 L568.9,179.2 L569.4,176.5 L569.9,184.8 L570.4,179.6 L571.0,195.6 L571.5,187.1 L572.0,178.8 L572.5,178.7 L573.0,180.3 L573.6,186.7 L574.1,175.2 L574.6,169.2 L575.1,173.3 L575.6,187.0 L576.2,177.3 L576.7,180.4 L577.2,172.3 L577.7,179.1 L578.2,176.4 L578.8,180.1 L579.3,169.0 L579.8,189.1 L580.3,193.9 L580.8,189.4 L581.4,175.6 L581.9,192.9 L582.4,196.2 L582.9,181.2 L583.4,185.2 L584.0,169.5 L584.5,180.6 L585.0,186.8 L585.5,188.5 L586.0,190.8 L586.6,181.0 L587.1,192.4 L587.6,179.8 L588.1,187.6 L588.6,183.0 L589.2,176.5 L589.7,198.5 L590.2,171.5 L590.7,173.9 L591.2,191.8 L591.8,180.1 L592.3,191.9 L592.8,185.9 L593.3,185.5 L593.8,185.6 L594.4,180.7 L594.9,189.1 L595.4,169.3 L595.9,187.7 L596.4,171.5 L597.0,174.7 L597.5,173.1 L598.0,167.7 L598.5,168.6 L599.0,173.3 L599.6,192.7 L600.1,187.3 L600.6,189.2 L601.1,180.6 L601.6,179.2 L602.2,186.7 L602.7,164.3 L603.2,180.6 L603.7,175.9 L604.2,204.7 L604.8,189.1 L605.3,179.4 L605.8,189.7 L606.3,187.1 L606.8,181.2 L607.4,179.7 L607.9,170.1 L608.4,193.6 L608.9,179.4 L609.4,186.3 L610.0,178.7 L610.5,173.6 L611.0,188.4 L611.5,174.6 L612.0,183.0 L612.6,181.6 L613.1,190.6 L613.6,183.5 L614.1,186.3 L614.6,166.4 L615.2,176.3 L615.7,166.3 L616.2,187.0 L616.7,177.5 L617.2,177.5 L617.8,184.7 L618.3,180.8 L618.8,164.2 L619.3,184.8 L619.8,174.9 L620.4,178.5 L620.9,192.3 L621.4,184.2 L621.9,176.6 L622.4,155.6 L623.0,177.7 L623.5,173.7 L624.0,203.6" stroke-opacity="0.35"/>
<path class="c1 thick" d="M364.3,25.9 L365.0,54.5 L365.8,60.8 L366.6,55.7 L367.4,58.5 L368.2,63.2 L368.9,63.0 L369.7,63.4 L370.5,66.4 L371.3,66.8 L372.1,70.2 L372.8,71.9 L373.6,77.5 L374.4,81.7 L375.2,82.9 L376.0,86.0 L376.7,85.5 L377.5,88.3 L378.3,89.8 L379.1,95.4 L379.9,97.6 L380.6,99.1 L381.4,102.6 L382.2,105.3 L383.0,104.8 L383.8,108.1 L384.5,108.4 L385.3,109.0 L386.1,108.6 L386.9,113.1 L387.7,115.4 L388.4,116.2 L389.2,120.4 L390.0,119.2 L390.8,120.9 L391.6,122.2 L392.3,123.0 L393.1,119.5 L393.9,125.0 L394.7,127.1 L395.5,129.9 L396.2,130.9 L397.0,129.7 L397.8,128.9 L398.6,131.2 L399.4,131.7 L400.1,133.9 L400.9,136.6 L401.7,136.6 L402.5,139.8 L403.3,139.7 L404.0,142.2 L404.8,144.0 L405.6,145.9 L406.4,146.0 L407.2,143.6 L407.9,146.3 L408.7,145.2 L409.5,144.0 L410.3,145.5 L411.1,144.7 L411.8,145.5 L412.6,147.3 L413.4,147.2 L414.2,149.4 L415.0,153.4 L415.7,152.9 L416.5,151.7 L417.3,154.7 L418.1,155.7 L418.9,155.5 L419.6,157.2 L420.4,158.0 L421.2,159.4 L422.0,162.5 L422.8,161.9 L423.5,162.7 L424.3,164.1 L425.1,163.8 L425.9,163.2 L426.7,164.7 L427.4,163.2 L428.2,164.8 L429.0,163.1 L429.8,161.1 L430.6,161.9 L431.3,161.8 L432.1,163.9 L432.9,163.7 L433.7,162.4 L434.5,162.4 L435.2,162.1 L436.0,163.1 L436.8,163.4 L437.6,165.5 L438.4,165.9 L439.1,165.7 L439.9,168.3 L440.7,166.4 L441.5,166.6 L442.3,169.4 L443.0,171.3 L443.8,173.5 L444.6,171.8 L445.4,171.5 L446.2,171.7 L446.9,171.4 L447.7,172.0 L448.5,174.6 L449.3,174.9 L450.1,171.3 L450.8,171.2 L451.6,172.0 L452.4,174.4 L453.2,174.6 L454.0,173.9 L454.7,172.8 L455.5,173.1 L456.3,170.5 L457.1,171.8 L457.9,172.5 L458.6,172.8 L459.4,174.5 L460.2,176.6 L461.0,176.7 L461.8,175.0 L462.5,173.8 L463.3,175.0 L464.1,173.8 L464.9,172.2 L465.7,174.5 L466.4,173.8 L467.2,175.8 L468.0,175.3 L468.8,175.4 L469.6,174.7 L470.3,172.8 L471.1,172.0 L471.9,172.5 L472.7,173.3 L473.5,173.5 L474.2,174.0 L475.0,173.1 L475.8,174.0 L476.6,176.1 L477.4,177.7 L478.1,178.1 L478.9,178.4 L479.7,179.7 L480.5,180.4 L481.3,179.5 L482.0,179.3 L482.8,177.6 L483.6,177.0 L484.4,176.4 L485.2,177.0 L485.9,174.0 L486.7,177.1 L487.5,178.2 L488.3,179.1 L489.1,179.1 L489.8,180.5 L490.6,180.6 L491.4,180.5 L492.2,177.7 L493.0,175.7 L493.7,176.2 L494.5,175.0 L495.3,175.4 L496.1,175.3 L496.9,176.3 L497.6,175.3 L498.4,176.8 L499.2,178.5 L500.0,178.3 L500.8,179.2 L501.5,177.9 L502.3,178.9 L503.1,179.1 L503.9,177.8 L504.7,177.9 L505.4,177.6 L506.2,177.5 L507.0,177.7 L507.8,179.5 L508.6,179.2 L509.3,179.3 L510.1,177.4 L510.9,182.8 L511.7,181.8 L512.5,181.4 L513.2,179.8 L514.0,180.2 L514.8,178.0 L515.6,180.0 L516.4,179.1 L517.1,179.8 L517.9,178.7 L518.7,177.4 L519.5,178.5 L520.3,156.5 L521.0,139.1 L521.8,130.0 L522.6,129.5 L523.4,132.2 L524.2,133.7 L524.9,136.1 L525.7,143.2 L526.5,150.1 L527.3,155.3 L528.1,159.8 L528.8,162.2 L529.6,164.8 L530.4,166.6 L531.2,170.3 L532.0,171.9 L532.7,173.6 L533.5,176.8 L534.3,178.6 L535.1,177.7 L535.9,176.7 L536.6,179.2 L537.4,180.6 L538.2,179.4 L539.0,179.2 L539.8,176.9 L540.5,175.4 L541.3,174.6 L542.1,177.7 L542.9,178.0 L543.7,179.8 L544.4,178.8 L545.2,178.9 L546.0,180.6 L546.8,180.5 L547.6,180.8 L548.3,180.7 L549.1,182.3 L549.9,183.0 L550.7,183.6 L551.5,181.4 L552.2,182.0 L553.0,182.2 L553.8,182.8 L554.6,182.2 L555.4,181.8 L556.1,181.5 L556.9,181.2 L557.7,181.8 L558.5,181.3 L559.3,182.8 L560.0,183.9 L560.8,181.6 L561.6,181.2 L562.4,182.8 L563.2,181.3 L563.9,180.9 L564.7,182.5 L565.5,181.7 L566.3,183.4 L567.1,181.9 L567.8,183.5 L568.6,182.4 L569.4,181.4 L570.2,181.3 L571.0,182.6 L571.7,185.9 L572.5,183.6 L573.3,182.1 L574.1,181.0 L574.9,180.3 L575.6,181.2 L576.4,182.2 L577.2,181.8 L578.0,178.9 L578.8,177.4 L579.5,178.4 L580.3,181.5 L581.1,181.0 L581.9,182.9 L582.7,184.2 L583.4,184.3 L584.2,180.9 L585.0,180.8 L585.8,180.7 L586.6,182.2 L587.3,183.0 L588.1,182.8 L588.9,181.3 L589.7,183.6 L590.5,181.8 L591.2,182.4 L592.0,180.9 L592.8,182.2 L593.6,182.2 L594.4,181.3 L595.1,183.3 L595.9,183.7 L596.7,181.8 L597.5,179.7 L598.3,178.7 L599.0,178.3 L599.8,180.4 L600.6,181.6 L601.4,181.2 L602.2,180.9 L602.9,178.3 L603.7,178.9 L604.5,183.0 L605.3,181.7 L606.1,182.4 L606.8,182.9 L607.6,182.0 L608.4,180.8 L609.2,178.0 L610.0,178.7 L610.7,178.0 L611.5,178.8 L612.3,179.2 L613.1,181.4 L613.9,180.3 L614.6,178.5 L615.4,179.4 L616.2,178.5 L617.0,177.6 L617.8,179.0 L618.5,179.8 L619.3,179.2 L620.1,178.7 L620.9,179.6 L621.7,180.4 L622.4,179.1 L623.2,179.1 L624.0,181.1"/>
<text class="t" x="430.0" y="120.0">EMA, β = 0.9</text>
<text class="t" x="525.7" y="66.0">spike at step 600</text>
</svg>
<figcaption>Figure 3. One training run with a loss spike at step 600 (simulation). Before: the raw loss jumps to 2.5, but with β = 0.99 the curve only rises from about 0.6 to 0.7, and its peak comes 23 steps late. After: the raw values are drawn in the background, and the light smoothing (β = 0.9) keeps the spike visible.</figcaption>
</figure>

In practice:

- Keep the raw values behind the smoothed line, use the same smoothing for every method, and give the setting in the caption.
- Smoothing removes noise *within* one run. It says nothing about differences *between* runs. For that, train several seeds and draw each one as a thin line. Or draw the mean with a shaded band, and say in the caption what the band is, for example a 95% interval.
- Never show only the best runs. Patterson et al. (2024) ran a known method with 30 seeds. The mean over all 30 was further from a famous published curve of that method than the mean over the best 5. They call picking the best seeds bad practice, because the reader then sees results that the method usually does not reach.

**Example outputs**, such as generated images or translations, can mislead in the same way. Suppose a model fails on 80% of inputs. If you try ten inputs, all ten fail with probability $$0.8^{10} \approx 0.11$$. So with probability $$1 - 0.11 = 0.89$$ you have at least one good example to show, although the model is usually wrong. State how you chose the examples: "the first eight test items", or "drawn at random". Give the baselines the same inputs and the same number of tries, and include failures.

## Colour, labels and captions

### Colour

Use colour to show information. Three kinds of data need three kinds of palette (sets of colours):

- **Categories** (methods, datasets): clearly different colours, such as blue, orange and green, at most five or six. Use the same colour for the same method in the whole paper.
- **Ordered values** (temperatures, number of examples per cell): a **sequential** colour map that goes steadily from dark to light, such as viridis, which runs from dark purple to yellow.
- **Values around a meaningful middle** (a change against a baseline, where 0 means no change): a **diverging** map, which goes from one colour through a neutral grey or white to another. Put the neutral colour exactly at the middle value.

Avoid rainbow maps such as jet, which runs from blue through green and yellow to red. Their brightness goes up and down although the values only go up, so they create edges that are not in the data and hide some that are (Crameri et al., 2020).

Up to 8% of men and 0.5% of women are colour-blind: they cannot tell some colours apart, most commonly certain reds and greens. In a sample of 4,964 images from biology papers, 12.8% would be hard to read for people with the most common form (Stevens et al., 2024). The eight colours chosen by Okabe and Ito can be told apart by most colour-blind readers. They do not help when the page is printed in grey, because then only the lightness of a colour is left. In that palette, orange and sky blue have almost the same lightness (about 70 on a scale of 100), so they turn into the same grey in a black-and-white print, and both are too pale for thin lines on white. So never show a difference by colour alone: add a name next to the line, a different marker shape, or a dashed line. A quick test is to print the page in grey.

### Labels

Write the name of each line next to its end instead of in a legend (a separate box that lists colours and names), so that the reader does not have to look back and forth. With many lines, colour yours and the strongest baseline, and draw the others in grey. Remove 3D effects, heavy grids and boxes. Edward Tufte's well-known books on charts advise erasing all ink that does not show data. This is useful against clutter, but plain charts are not always better for the reader. In an experiment with 20 people, decorated charts were read as accurately as plain ones and remembered better weeks later (Bateman et al., 2010).

### Captions and diagrams

The caption should let a reader understand the figure without the text: what is plotted, what the bars or bands mean, how many runs, and what to conclude. The NeurIPS 2026 template asks for a key take-away message in every caption.

A **method diagram** is the figure that shows the parts of your method and how data flow between them. It more often suffers from missing information than from ugly drawing. A set of guidelines for neural network diagrams, built from interviews with 12 researchers (Marshall et al., 2025), includes these: show the input and output of the whole system, use one kind of arrow for data flow, follow one concrete example, such as one sentence, from input to output, name things precisely (the name of the model you used, "BERT", instead of only "embedding"), and do not colour for decoration. If an image generator drew the diagram, check every box and arrow against the method, because such a tool can draw a diagram that looks professional and still connects the wrong parts.

## Tables

Use a table when readers need exact numbers, and a chart when they need to see a pattern (Figure 4). Put a very large table in the appendix, for readers who look up single numbers, and show its main comparison as a plot in the text.

<figure class="nb-fig">
<svg viewBox="0 0 640 190" width="640" role="img" aria-label="The same results table twice. Left: boxed cells, centred numbers with four decimals, no units. Right: three horizontal rules, aligned numbers with one decimal and intervals, units in the header">
<text class="tb" x="4.0" y="16.0">before</text>
<text class="tb" x="300.0" y="16.0">after</text>
<line class="ax" x1="4.0" y1="30.0" x2="4.0" y2="142.0"/>
<line class="ax" x1="84.0" y1="30.0" x2="84.0" y2="142.0"/>
<line class="ax" x1="148.0" y1="30.0" x2="148.0" y2="142.0"/>
<line class="ax" x1="204.0" y1="30.0" x2="204.0" y2="142.0"/>
<line class="ax" x1="262.0" y1="30.0" x2="262.0" y2="142.0"/>
<line class="ax" x1="4.0" y1="30.0" x2="262.0" y2="30.0"/>
<line class="ax" x1="4.0" y1="58.0" x2="262.0" y2="58.0"/>
<line class="ax" x1="4.0" y1="86.0" x2="262.0" y2="86.0"/>
<line class="ax" x1="4.0" y1="114.0" x2="262.0" y2="114.0"/>
<line class="ax" x1="4.0" y1="142.0" x2="262.0" y2="142.0"/>
<text class="tb tc" x="44.0" y="48.0" style="font-size:11.5px">Method</text>
<text class="tb tc" x="116.0" y="48.0" style="font-size:11.5px">Acc.</text>
<text class="tb tc" x="176.0" y="48.0" style="font-size:11.5px">Params</text>
<text class="tb tc" x="233.0" y="48.0" style="font-size:11.5px">Time</text>
<text class="t tc" x="44.0" y="76.0" style="font-size:11.5px">baseline A</text>
<text class="t tc" x="116.0" y="76.0" style="font-size:11.5px">84.4000</text>
<text class="t tc" x="176.0" y="76.0" style="font-size:11.5px">25557032</text>
<text class="t tc" x="233.0" y="76.0" style="font-size:11.5px">4.1</text>
<text class="t tc" x="44.0" y="104.0" style="font-size:11.5px">baseline B</text>
<text class="t tc" x="116.0" y="104.0" style="font-size:11.5px">84.8</text>
<text class="t tc" x="176.0" y="104.0" style="font-size:11.5px">28.6M</text>
<text class="t tc" x="233.0" y="104.0" style="font-size:11.5px">.0052</text>
<text class="tb tc" x="44.0" y="132.0" style="font-size:11.5px">ours</text>
<text class="tb tc" x="116.0" y="132.0" style="font-size:11.5px">85.2000</text>
<text class="tb tc" x="176.0" y="132.0" style="font-size:11.5px">31.2M</text>
<text class="tb tc" x="233.0" y="132.0" style="font-size:11.5px">9.35</text>
<line class="cm thick" x1="300.0" y1="30.0" x2="636.0" y2="30.0"/>
<line class="cm thin" x1="300.0" y1="74.0" x2="636.0" y2="74.0"/>
<line class="cm thick" x1="300.0" y1="158.0" x2="636.0" y2="158.0"/>
<text class="t" x="306.0" y="50.0">Method</text>
<text class="t" x="468.0" y="48.0" text-anchor="end">Accuracy ↑</text>
<text class="ts" x="468.0" y="64.0" text-anchor="end">(%)</text>
<text class="t" x="546.0" y="48.0" text-anchor="end">Params</text>
<text class="ts" x="546.0" y="64.0" text-anchor="end">(M)</text>
<text class="t" x="630.0" y="48.0" text-anchor="end">Latency ↓</text>
<text class="ts" x="630.0" y="64.0" text-anchor="end">(ms)</text>
<text class="t" x="306.0" y="95.0">baseline A</text>
<text class="t" x="430.0" y="95.0" text-anchor="end">84.4</text>
<text class="ts" x="468.0" y="95.0" text-anchor="end">± 0.5</text>
<text class="tb" x="546.0" y="95.0" text-anchor="end">25.6</text>
<text class="tb" x="630.0" y="95.0" text-anchor="end">4.1</text>
<text class="t" x="306.0" y="120.0">baseline B</text>
<text class="t" x="430.0" y="120.0" text-anchor="end">84.8</text>
<text class="ts" x="468.0" y="120.0" text-anchor="end">± 0.5</text>
<text class="t" x="546.0" y="120.0" text-anchor="end">28.6</text>
<text class="t" x="630.0" y="120.0" text-anchor="end">5.2</text>
<text class="t" x="306.0" y="145.0">ours</text>
<text class="tb" x="430.0" y="145.0" text-anchor="end">85.2</text>
<text class="ts" x="468.0" y="145.0" text-anchor="end">± 0.7</text>
<text class="t" x="546.0" y="145.0" text-anchor="end">31.2</text>
<text class="t" x="630.0" y="145.0" text-anchor="end">9.4</text>
<text class="ts" x="306.0" y="177.0">mean ± half-width of the 95% interval, 5 seeds; bold: best mean</text>
</svg>
<figcaption>Figure 4. The same invented results as a careless and a careful table. After: no vertical lines, one unit per column, numbers aligned so that digits line up, no more decimals than the noise allows, and bold used by one stated rule, also when it favours a baseline (schematic).</figcaption>
</figure>

- **Lines.** Use three horizontal rules: top, under the header, bottom. The manual of `booktabs`, an add-on for tables in the typesetting system LaTeX that conference templates recommend, says the same: never use vertical rules, never use double rules.
- **Digits.** If the interval is ± 0.5, the true mean of 84.4 may well be 84.1 or 84.8, so a second decimal such as 84.43 tells the reader nothing. Give every number in a column the same number of decimals and align on the decimal point.
- **Units and direction.** Put units in the header, and an arrow that says whether higher or lower is better.
- **Bold.** Say what it means. Bold for the highest mean suggests a winner even when the gap could be chance. A more honest rule is to bold the best method and every method whose difference from it has an interval that contains zero.

## Make it at the right size, from code

The most common technical fault is tiny text, and it has a simple cause: a figure drawn large and shrunk later. Matplotlib, the most common plotting library in Python, draws a figure 6.4 inches wide with 10-point text by default. (A point is the unit of text size, 1/72 of an inch.) Place the figure in a column that is 3.25 inches wide, and everything shrinks to $$3.25 / 6.4 = 0.51$$ of its size. The text ends up at about 5 points, while the paper around it uses 10. ICML's accessibility guide asks for figure text no smaller than the caption text.

The fix is to **draw at the final size** and include the file without scaling. Put the settings in one style file and use it for every figure in the paper. The first line sets the width and height in inches. The font settings make the text look like the text of the paper, and the two `fonttype` lines keep the text in the saved file searchable:

```ini
# paper.mplstyle: figures drawn at their printed size
figure.figsize: 3.25, 2.1          # one column of a two-column ICML page
figure.constrained_layout.use: True
savefig.bbox: standard             # not "tight": tight changes the width
savefig.dpi: 300                   # only for PNG and rasterised parts

font.family: serif
font.serif: Times New Roman, STIXGeneral
mathtext.fontset: stix
font.size: 9
legend.fontsize: 8
xtick.labelsize: 8
ytick.labelsize: 8

lines.linewidth: 1.2
axes.spines.top: False
axes.spines.right: False
legend.frameon: False
image.cmap: viridis

# blue, vermilion, green, purple, black: Okabe-Ito without the pale colours
axes.prop_cycle: cycler(color=["0072B2", "D55E00", "009E73", "CC79A7", "000000"])

pdf.fonttype: 42                   # embed TrueType fonts, not Type 3
svg.fonttype: none                 # keep text as text
```

Load it with `plt.style.use("paper.mplstyle")`. For a one-column page such as NeurIPS, where the text is 5.5 inches wide, set the width to 5.5.

Three habits save time later:

- **Save charts and diagrams as PDF.** A PDF stores lines and letters as shapes, so it stays sharp at any zoom. PNG and JPEG store a fixed grid of pixels. Use PNG for screenshots and photos, or JPEG if the file is too large. A scatter plot with a million points makes a huge PDF, because every point is stored as its own shape. Pass `rasterized=True` when you draw the points: they are then saved as pixels, and the text stays sharp.
- **Make one script per figure**, which reads saved results and writes the file. Do not correct numbers or labels by hand in a drawing program. When a reviewer asks for one more baseline, you rerun one command ([[Experiment Tracking and Reproducibility]]).
- **Redraw for a talk**: fewer lines, thicker strokes, larger text. The audience has seconds and cannot zoom.

Finally, write a short **alt text**, a description in words that is stored with the figure. Blind readers use a program that reads the page aloud, and for a figure it reads this text. In LaTeX: `\includegraphics[alt={Accuracy against number of labels; our method reaches 85% with a quarter of the labels}]{curve.pdf}`. State what the figure shows, not only its type.

Then test it: show the figure for ten seconds to someone who has not read the paper, and ask what it says. If the answer is not the sentence you wrote before you started ("after this figure, the reader should believe that ..."), change the figure.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A bar chart of three accuracies between 84% and 86% starts its axis at 84%. What is wrong, and what do you draw instead?</summary>

The length of a bar stands for its value, so a cut axis makes differences look larger than they are. Here the bar for 86% has height 2 and a bar for 85% has height 1, so 86% looks twice as good as 85%. Draw dots, whose position is what counts, on an axis near the data, and add every seed and an interval so that the reader can see whether the difference is larger than the noise ([Choose an axis that does not exaggerate](#choose-an-axis-that-does-not-exaggerate)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two 95% confidence intervals overlap slightly. A colleague concludes that the methods do not differ. Is that right?</summary>

No. With many runs and equal standard errors, intervals that just touch already mean $$p \approx 0.006$$: if the methods were equally good, so large a gap would appear in only about 0.6% of experiments. So intervals can overlap a little although the difference is clear. Compute the interval of the difference, paired by seed or task when possible ([Do not judge by overlap](#do-not-judge-by-overlap)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You smooth a loss curve with $$\beta = 0.99$$. How far does it run behind a steady trend, and why is a smooth curve not evidence of a stable method?</summary>

It runs $$\beta / (1 - \beta) = 0.99 / 0.01 = 99$$ steps behind. Smoothing removes the noise within one run, so any run looks calm. Stability means that different seeds give similar curves, and only more runs can show that ([Learning curves](#smoothing-learning-curves)).

</details>

## Learn more

- Wilke, [Fundamentals of Data Visualization](https://clauswilke.com/dataviz/): a free book of good and bad versions of the same plots. The best place to start.
- Rougier et al., [Ten Simple Rules for Better Figures](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003833): a short read. Rougier's [Scientific Visualization](https://github.com/rougier/scientific-visualization-book) goes deep into matplotlib.
- Stanford [CS448B](https://magrawala.github.io/cs448b-fa25/) (Fall 2025) and UW [CSE512](https://courses.cs.washington.edu/courses/cse512/26sp/) (Spring 2026): slides and readings.
- How people read charts: [Heer and Bostock](https://homes.cs.washington.edu/~jheer/files/2010-MTurk-CHI.pdf), [Davis et al.](https://arxiv.org/abs/2212.10533), and on cut axes [Correll et al.](https://arxiv.org/abs/1907.02035) and [Yang et al.](https://doi.org/10.1016/j.jarmac.2020.10.002). On decorated charts, [Bateman et al.](https://vis.csail.mit.edu/classes/6.859/readings/pdfs/Bateman-UsefulJunk.pdf)
- Showing variation: [Weissgerber et al.](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1002128) on small samples, [Agarwal et al.](https://arxiv.org/abs/2108.13264) on few runs and many tasks (with the `rliable` library), [Patterson et al.](https://arxiv.org/abs/2304.01315) on learning curves.
- Colour: [Crameri et al.](https://www.nature.com/articles/s41467-020-19160-7), [Okabe and Ito](https://jfly.uni-koeln.de/color/), [Stevens et al.](https://elifesciences.org/articles/95524)
- [Marshall et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12366753/) on neural network diagrams, and the [booktabs manual](https://mirrors.ctan.org/macros/latex/contrib/booktabs/booktabs.pdf) on tables.
