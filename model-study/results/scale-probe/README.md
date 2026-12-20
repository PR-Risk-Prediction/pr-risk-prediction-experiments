Exploratory probe, 20 December 2026: does config E's model use the code when the file embeddings are rescaled?
Kafka, validation only. `raw` is study/graphs/kafka_E. `z` is the same graphs with each of the 768 file-embedding
columns standardised: minus its mean, divided by its standard deviation, both over the training PRs' file nodes.
`block` subtracts the same means and divides everything by one number (0.0741), so the 768 columns together spread as
much as the 10 standardised file numbers. The z and block graphs were scratch copies.
