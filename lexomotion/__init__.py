"""LexoMotion: grounding language-model reasoning in safe manoeuvres for mobile
robot navigation.

The navigation loop has four stages (Think, Ground, Act, Learn):

* **Think**: the robot state is written as text, two passages of the operating
  documents are retrieved (:mod:`lexomotion.rag`) and a language model writes a
  short reasoning and one tactical directive (:mod:`lexomotion.llm`).
* **Ground**: a BERT classifier maps the directive and the current state to one
  of ten executable manoeuvres (:mod:`lexomotion.classifier`).
* **Act**: the manoeuvre runs for one second at 20 Hz behind a kinematic safety
  filter (:mod:`lexomotion.actions`, :mod:`lexomotion.safety`).
* **Learn**: a dual-reward loop retrains the classifier on decisions with a
  positive advantage and the language model (STaR + GRPO) on the others
  (:mod:`lexomotion.learning`, ``scripts/loop.py``).
"""

__version__ = "1.0.0"
