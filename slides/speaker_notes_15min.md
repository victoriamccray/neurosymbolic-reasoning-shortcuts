# Speaker notes: 15-minute talk

For `slides/deck_15min.html`. Press `S` in the deck to see these notes in the speaker view. About 50 seconds per slide.

**1. Title**

Hi, I'm Victoria McCray from Northeastern. This talk is about a model that gets the right answer for the wrong reason. Everything I show can be run in the notebook that comes with the slides.

**2. A horse that could not do arithmetic**

Clever Hans answered arithmetic questions by tapping his hoof and was right 89% of the time. Pfungst changed one thing: the questioner didn't know the answer. Accuracy fell to 6%. Hans was reading the questioner's posture. Success alone doesn't tell you the mechanism, and that is the whole talk.

**3. Measuring algorithmic bias across several fields**

Every field that measures something hidden has this gap and its own name for it: the Clever Hans effect, construct irrelevant variance, construct validity. In neurosymbolic AI the hidden thing is the concepts. The fix is the same everywhere: report the outcome and the evidence about the mechanism separately.

**4. Related concepts in algorithmic bias**

Three related failures. Underrepresentation is missing data. Label proxies, as in Obermeyer et al., where predicting cost stood in for need. A reasoning shortcut is different: the label is right but the concepts are wrong. Coston shows how to test claims like these, and that testing logic runs through this talk.

**5. What a neurosymbolic model does**

A neural encoder predicts concepts such as red light or pedestrian, and a fixed rule turns them into actions. Only the action is labelled. Marconato et al. name four places a shortcut can enter: the rule, the data, the loss and the encoder. I'll show examples for three; the objective is covered from the literature.

**6. Definition**

A reasoning shortcut needs two things. The model is as good as it can get on the training objective, and its concepts mean something else. Both matter, because a low concept score alone could just mean undertraining. Telling those apart is the core skill.

**7. Before any network: three concepts and one rule**

The smallest example. Three yes-or-no concepts, and the label is 1 when an odd number are on. There are only eight possible inputs, and we observe all of them. Ask yourself: how many ways of reading the concepts reproduce every label?

**8. The rule alone leaves four concept mappings**

Four. The intended reading, plus flipping any two concepts, because two flips cancel out in XOR. Flipping one or all three breaks the labels. So even with perfect data the rule can't tell four meanings apart, and more data can't help. This is prior knowledge.

**9. MNIST-Addition: how the encoder sees the pair**

Two handwritten digits go in, the guessed digits are added, and training only checks the sum. The disentangled encoder reads each image on its own. The entangled one reads both together. Ask the audience: which learns better digits? Pause before moving on.

**10. MNIST-Addition: the comparison and the ceiling check**

The disentangled encoder learns the digits, with concept F1 around 0.97 to 0.99. The entangled one is perfect on its training pairs but only 65% right on new pairs. With 60 times more data, held-out accuracy reaches 0.90, but concept F1 only reaches 0.53. That's persistent misalignment. It still misses the ceiling check, so a shortcut is not yet established.

**11. A second rule over the same concepts**

Knowing only the sum leaves many digit pairs. Knowing the sum and the product fixes the pair, though not which image is which. A second rule removes wrong meanings. Marconato et al. class this multi-task mitigation under prior knowledge.

**12. Concept F1 under one rule and under two rules**

In their restricted-data experiment, concept F1 goes from 0% to 99.8% once multiplication is added. I cite this rather than reproduce it: my addition-only runs never reached the ceiling, so a local number wouldn't have been a fair test.

**13. A driving scenario**

The field's standard example. If pedestrians and red lights always appear together, a model can call a pedestrian a red light and still stop correctly. Under a second rule, where an emergency vehicle may pass a red light but never a pedestrian, the same mistake becomes a dangerous GO. Real dashcam models make this mistake.

**14. The shift test**

Our synthetic version. In training the two concepts always occur together, so the light encoder learns to always say not red, yet in-distribution accuracy is 99%. Test every combination: three cells are fine, and red light with no pedestrian scores 0.02. The model drives through red lights.

**15. Concept supervision: the measured trade off**

Supervising the concepts directly helps: shift accuracy rises from 0.74 to 0.84. But GO scenes drop from 0.99 to 0.87. The light sensor is noisy, so it sometimes sees red on a green light, and the OR rule turns that into STOP. At lambda 1, 98% of in-distribution errors are false stops. That's specific to this simulator.

**16. Stage-dependent mechanisms and diagnostics**

One lesson across four examples. Training accuracy was high in every trained model, while concept quality ranged from 0.99 to 0.00. Each case needed a different check to catch it.

**17. Closing challenge**

State the mechanism you claim, then run a test that could contradict it. Reviewers did exactly that to these materials, and the corrections are in the notebook. So, what evidence would convince you a learned concept means what you think it means? Thank you, and thanks to the Burroughs Wellcome Fund and the NeurIPS Foundation for supporting my attendance.

**18. References** (leave up during questions)

- Andolfi & Giunchiglia (2025). arXiv:2510.25497.
- Bortolotti, Marconato, Carraro, Morettin et al. (2024). A Neuro-Symbolic Benchmark Suite for Concept Quality and Reasoning Shortcuts (rsbench). *NeurIPS Datasets & Benchmarks*. arXiv:2406.10368.
- Coston (2026). Falsifying Discriminant Validity of Predictive Algorithms. arXiv:2601.17146.
- Jacobs & Wallach (2021). Measurement and Fairness. *FAccT*.
- Lapuschkin, Wäldchen, Binder, Montavon, Samek & Müller (2019). Unmasking Clever Hans predictors and assessing what machines really learn. *Nature Communications* 10:1096.
- Marconato, Bortolotti, van Krieken, Vergari, Passerini & Teso (2024). BEARS Make Neuro-Symbolic Models Aware of their Reasoning Shortcuts. *UAI*. arXiv:2402.12240.
- Marconato, Teso, Vergari & Passerini (2023). Not All Neuro-Symbolic Concepts Are Created Equal: Analysis and Mitigation of Reasoning Shortcuts. *NeurIPS*. arXiv:2305.19951.
- Messick (1995). Validity of psychological assessment. *American Psychologist* 50(9).
- Obermeyer, Powers, Vogeli & Mullainathan (2019). Dissecting racial bias in an algorithm used to manage the health of populations. *Science* 366:447.
- Pfungst (1911). *Clever Hans (The Horse of Mr. von Osten)*, trans. C. L. Rahn. Henry Holt.
- Xu et al. (2020). Explainable object-induced action decision for autonomous vehicles (BDD-OIA). *CVPR*.
