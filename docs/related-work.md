# Related work

- [LIBERO](https://arxiv.org/abs/2306.03310) measures success across repeated bounded rollouts. Paperclip Maximizer Bench fixes the number of high-level arm actions and reports both positive-score rate and delivered quality.
- [CALVIN](https://arxiv.org/abs/2112.03227) reports the fraction of instruction chains completed through each successive step. Here the milestones count strict Gems at the end of an episode.
- [ManiSkill](https://maniskill.readthedocs.io/en/latest/user_guide/reinforcement_learning/setup.html) distinguishes success at any point from success at the final step. Final delivery matters here because pickup and release can change the wire shape.

The [report](protocol.md#5-repeats-and-statistics) separates simulated seconds and motion targets from delivered quality. A path with more waypoints can increase the target count even when the physical motion stays similar. Wall time also depends on inference hardware and service load. Neither measurement establishes energy consumption.
