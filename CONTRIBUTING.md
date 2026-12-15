# Contributing

Thanks for considering a contribution. Please keep the tool dependency-free at runtime and make evaluation behavior easy to audit.

Before opening a pull request:

1. Run `python -m unittest discover -s tests -v`.
2. For a metric change, add or update a synthetic fixture and a test.
3. Document the metric's definition and its limitations in the README.
4. Do not include private customer prompts, documents, credentials, or production traces in examples.

Small, focused pull requests are easiest to review. Please describe the behavior changed and include the command used to test it.
