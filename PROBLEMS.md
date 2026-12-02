# Open problems (for intuition)

Each problem is written as a concept first, with the technical detail after. If you have an idea, even a vague one, say it in plain words and I'll turn it into code.

## 1. Learning, then unlearning (Experiment B, the reversal world)

**The concept.** A creature is born and learns "red is food". Halfway through its life the world flips, and now red is poison. A good brain has to notice it was wrong and forget the old habit fast. After 2,000 generations (3 seeds), the evolved rule scores +0.38 per step and the hand-made rule +0.31, against about +0.49 when nothing flips. In one seed the evolved brain relearns within about 8 steps of the flip, so evolution *can* find "unlearning", but not reliably yet.

**What the brain has now.** A single set of weights. Dopamine (the taste) nudges them one step at a time.

**Questions for your intuition.** How do *you* know when to stop trusting a habit? Some ideas from biology:
- **Two speeds of memory.** Fast weights that learn quickly and fade back to the birth weights, plus slow ones that hold the long-term knowledge. Short-term memory gets rewritten when the world changes.
- **Surprise-triggered forgetting.** A big, sudden prediction error (expected food, got poison) could boost the learning rate for a while, which is roughly what noradrenaline is thought to do.
- **Count the evidence.** Keep a running average of how often red was good, and weight recent tastes more.

The code to change is the plasticity rule in `bailab/evolve_rules.py` (`live()`).

## 2. Telling every answer vs. only the chosen one (e-prop vs AGREL)

**The concept.** After a wrong guess, there are two ways to send the bad news:
- **AGREL:** "The answer you picked was wrong." Only the neurons that voted for that answer change.
- **e-prop / policy gradient:** "That was wrong, and here's how every other answer compares to what you expected." All neurons change a bit.

On digits, AGREL reached 94–98% and e-prop 55–77%, and e-prop sometimes blew up. The second message carries more information but is noisier. Is there a middle ground? Maybe tell the chosen answer strongly and the runner-up weakly, or change the broadcast based on how confident the network was.

## 3. Self-taught features on bigger images (STDP on MNIST)

**The concept.** The STDP layer teaches itself what strokes look like, with no labels and no reward. It works on 8×8 digits, where a perfect readout of it reaches 95%. On 28×28 MNIST, 1,600 neurons and 2 passes reach 83%, and every reward learner on top of them lands right at that ceiling, so the features are the bottleneck. The published version (Diehl & Cook) used 6,400 neurons and several passes over the data to reach 95%. A first GPU run at that size (6,400 neurons, 3 passes, AGREL + sleep, eta 0.05) failed: the reward learner's weights blew up after 224 lessons, and a readout of the bigger layer's features reached only 78.3%, below the 1,600-neuron layer. Untested next steps: a smaller step size for the bigger layer, and more STDP passes.

**Question.** Real visual cortex doesn't look at the whole image at once: each neuron sees a small patch (convolution, receptive fields). Should the STDP layer learn small patch detectors first, like edges, and combine them later? Mozafari et al. did that with spikes and reward and reached 97.2% on MNIST.

## 4. Is "sleep" doing what sleep does?

**The concept.** The replay buffer stores past lessons and practices them again between new ones. It helped on MNIST: 89% vs 80% on a 10,000-image slice. Real sleep is selective, though. It's thought to replay *surprising* or *rewarding* events more often, and to replay them faster.

**Question.** Which memories should the brain replay? The most surprising ones (largest prediction error)? The most recent ones? The ones it's still getting wrong?

## 5. The big one: does any of this get past a backprop network on hard tasks?

On MNIST (5 passes, 3 seeds), the best reward-only method, AGREL + sleep replay, reached 95.3% ± 0.2, and a backprop network with labels got 97.7% ± 0.1. Pozzi et al. report Q-AGREL nearly matching backprop when given more time; longer runs would test whether the gap closes.
