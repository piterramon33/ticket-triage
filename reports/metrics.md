# Evaluation

Cross-validation: 15 folds over 190 tickets. Fresh: 36 tickets written after the model and rules were finished. Target accuracy for tickets that skip a person: 95%.

| | Cross-validation (mean ± sd) | Fresh tickets |
|---|---:|---:|
| Category accuracy | 56% ± 7% | 75% |
| Category macro-F1 | 54% ± 7% | 74% |
| Routed without a person | 8% ± 8% | 0% |
| **Accuracy of those** | **77% ± 29% | -** |
| Urgent tickets found, model alone | 13% ± 13% | 43% |
| **Urgent tickets found, model + rules** | **88% ± 15% | 57%** |
| Flagged urgent that really were | 73% ± 19% | 80% |

Always answering the most common category would be right 18% of the time.
Training takes 26.27 s; one ticket takes 197.92 ms.

## Fresh tickets put in the wrong category

| Ticket | Label | Predicted |
|---|---|---|
| The price in my confirmation email is higher than the one shown in the | billing | account |
| No me ha llegado la factura del pedido de la semana pasada | billing | delivery |
| Got refunded for the wrong item, I returned the shirt not the trousers | billing | returns |
| Which courier do you use for Ireland? | delivery | other |
| I'd like to swap these trainers for a size 9 | returns | technical |
| The kettle's handle snapped off and boiling water went everywhere, my  | returns | delivery |
| ¿Puedo devolver algo comprado en rebajas? | returns | other |
| Reset link says it has expired every time I click it | account | delivery |
| Nobody can pay right now, card payments fail for everyone in our offic | technical | billing |

## Fresh urgent tickets not flagged urgent

- Me han cargado 400 euros y no reconozco esa compra
- It's insulin supplies and the delivery failed twice, I need them by to
- I'm getting login alerts from another country, I'm not travelling
