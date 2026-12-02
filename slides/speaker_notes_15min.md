# Speaker notes: 15-minute talk

For `slides/deck_15min.html`. Press `S` in the deck for the speaker view. About 50 seconds per slide.

**1. Title**

Victoria McCray, Northeastern. The topic is models that produce correct outputs from incorrect concepts. All results are reproducible in the accompanying notebook.

**2. A horse that could not do arithmetic**

Clever Hans answered arithmetic questions correctly 89% of the time. When the questioner did not know the answer, accuracy fell to 6%. The horse was reading the questioner's posture. Correct output did not identify the mechanism.

**3. Measuring algorithmic bias across several fields**

Several fields measure a hidden property through an observed score. Each has a term for the gap between the two. In neurosymbolic AI the hidden property is the concepts. The common practice is to report the outcome and the mechanism evidence separately.

**4. Related concepts in algorithmic bias**

Three related failures. Underrepresentation is missing data. A proxy label replaces the intended target, as with cost for need in Obermeyer et al. A reasoning shortcut keeps the correct label but uses incorrect concepts. Coston gives a falsification test for related claims.

**5. What a neurosymbolic model does**

An encoder predicts concepts. A fixed rule maps concepts to actions. Only the action is labelled. Marconato et al. identify four factors: the rule, the data, the loss and the encoder. Three are shown experimentally here. The objective is covered from the literature.

**6. Definition**

Two conditions. The model is near optimal on the training objective. Its concepts differ from the ground truth. A low concept score alone is also consistent with undertraining, so both conditions are checked.

**7. Before any network: three concepts and one rule**

Three binary concepts. The label is their XOR. All eight inputs are observed. The question is how many concept mappings reproduce every label.

**8. The rule alone leaves four concept mappings**

Four. The identity, and the three mappings that flip two concepts. Flipping one or three changes the label. With complete data the rule still cannot distinguish these four. This is the prior knowledge factor.

**9. MNIST-Addition: how the encoder sees the pair**

Two digit images, a fixed addition rule, and supervision on the sum only. The disentangled encoder processes each image separately. The entangled encoder processes both together. Pause for the prediction.

**10. MNIST-Addition: the comparison and the ceiling check**

Disentangled: held-out concept F1 0.97 to 0.99. Entangled at 2,000 pairs: 100% on training pairs, 65% held-out, F1 0.47. At 120,000 pairs: 90% held-out, F1 0.53. Concept quality does not improve with data. The ceiling check is not met, so the shortcut is not established.

**11. A second rule over the same concepts**

The sum alone admits several digit pairs. Sum and product determine the unordered pair. The second rule removes alternative mappings. Marconato et al. classify this under prior knowledge.

**12. Concept F1 under one rule and under two rules**

Reported result, restricted data support: concept F1 0% with addition, 99.8% with addition and multiplication. Not reproduced here, because local addition-only runs did not reach the ceiling.

**13. A driving scenario**

Pedestrian and red light co-occur in training, so a model can label a pedestrian as a red light and still stop. Under a second rule that allows emergency vehicles through red lights, this produces an incorrect GO. The same error is reported on BDD-OIA.

**14. The shift test**

Synthetic version. The concepts always co-occur in training. The light encoder outputs not red for every input. In-distribution accuracy is 0.99. On an independent test, three cells score 0.99 and red light without pedestrian scores 0.02.

**15. Concept supervision: the measured trade off**

Concept supervision raises shift accuracy from 0.74 to 0.84 and lowers GO-scene accuracy from 0.99 to 0.87. The light sensor is noisy, so supervised predictions include false reds, and the OR rule converts them to STOP. At lambda 1, 98% of in-distribution errors are false stops. The effect is specific to this simulator.

**16. Stage-dependent mechanisms and diagnostics**

Training accuracy was high for every trained model. Concept quality ranged from 0.99 to 0.00. Each case required a different check.

**17. How this compares with the two alternatives**

End-to-end neural models have strong perception and weak explicit semantics. Symbolic systems are transparent but struggle with perception. Neurosymbolic models combine both, and the open question is whether the learned symbols mean what was intended. The formal analysis is recent, from 2023 to 2026.

**18. Closing challenge**

State the claimed mechanism and run a test that could contradict it. The corrections made after review are documented in the notebook. Thanks to the Burroughs Wellcome Fund and the NeurIPS Foundation.

**19. References.** Leave up during questions.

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
