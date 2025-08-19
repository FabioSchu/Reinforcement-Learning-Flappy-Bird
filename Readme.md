## 1 Wahl und Beschreibung der RL-Umgebung
Für dieses Projekt wurde eine eigene Reinforcement-Learning-Umgebung auf Basis des Spiels
Flappy Bird entwickelt. Die Entscheidung fiel auf dieses Szenario, da es ein einfaches,
aber nicht triviales Problem darstellt, das sich gut für den Einsatz und das Testen von RLAlgorithmen
eignet. Ziel ist es, dass ein Agent lernt, einen Vogel durch eine Reihe von Hindernissen
zu steuern, ohne mit diesen zu kollidieren. Dabei muss er zum richtigen Zeitpunkt
fliegen oder fallen, um durch die Lücken zwischen den Röhren zu gelangen.
Die Umgebung wurde vollständig in Python mithilfe von pygame programmiert und an das
gymnasium-Interface angepasst. Der Observationsraum besteht aus einem Vektor mit fünf
normalisierten Werten: der vertikalen Position und Geschwindigkeit des Vogels, dem horizontalen
Abstand zur nächsten Röhre sowie der oberen und unteren Position der Lücke, durch
welche der Vogel fliegen musst. Der Aktionsraum ist diskret und umfasst zwei Möglichkeiten:
entweder der Vogel flattert und gewinnt dadurch an Höhe oder er tut nichts und verliert
dadurch durch die definierte Schwerkraft an Höhe.
Für jeden überlebten Zeitschritt gibt es eine kleine positive Belohnung. Gelingt es dem Agenten,
eine Röhre zu passieren, erhält er eine zusätzliche Belohnung. Bei einer Kollision mit einer
Röhre oder dem Spielfeldrand endet die Episode und es wird ein negativer Reward vergeben.
Zusätzlich wurde ein kleiner Bonus implementiert, wenn der Vogel möglichst mittig durch
die Lücke fliegt. Dieses Reward-Shaping hilft dem Agenten, ein stabileres Flugverhalten zu
entwickeln und nicht nur auf kurzfristiges Überleben zu optimieren.
Die Umgebung ist kompakt, visuell nachvollziehbar und lässt sich e!zient trainieren. Sie
eignet sich daher gut, um zentrale RL-Konzepte wie Policy-Optimierung, Exploration und
Belohnungsmodellierung praktisch umzusetzen.

## 2 Entwicklung des RL-Agenten
Für das Training des Agenten kam der Proximal Policy Optimization (PPO) Algorithmus
zum Einsatz. Dieser wurde gewählt, da er gut mit kontinuierlichen Beobachtungsräumen und
diskreten Aktionsräumen zurechtkommt und in vielen Szenarien stabiler lernt als klassische
Policy-Gradient-Methoden. PPO beschränkt die Größe der Policy-Updates durch ein sogenanntes
Clipping-Verfahren. Dadurch wird vermieden, dass sich die Policy von einer Iteration
zur nächsten zu stark verändert. Dieses Verhalten reduziert die Gefahr, dass bereits erlernte
Strategien durch zu große Gradienten wieder überschrieben werden, wodurch ein Agent nicht
nachhaltig lernen kann.
Das zugrundeliegende neuronale Netz folgt einer klassischen Actor-Critic-Architektur. Es besteht
aus drei vollvernetzten Schichten mit ReLU-Aktivierung, die auf einen gemeinsamen Feature-Extraktor aufbauen. Danach verzweigt sich das Netz in zwei Ausgabeschichten: eine
für die Policy (Actor), die eine Wahrscheinlichkeitsverteilung über die Aktion „fliegen“ erzeugt,
und eine für die Wertfunktion (Critic), die den erwarteten zukünftigen Reward des aktuellen
Zustands schätzt. Für die Aktionsauswahl wurde eine Bernoulli-Verteilung verwendet, da es
sich um ein binäres Entscheidungsproblem handelt.
Während des Trainings sammelt der Agent in jeder Episode sogenannte Rollouts, also Zustände,
Aktionen, Rewards, Log-Wahrscheinlichkeiten und vom Netz geschätzte Werte. Anhand
dieser Daten werden anschließend die Rückgaben und Advantage-Werte berechnet. Letztere
werden mithilfe von Generalized Advantage Estimation (GAE) bestimmt, was zu stabileren
Gradienten und besseren Updates führt. Nach dem Sammeln eines vollständigen Rollouts
erfolgt das eigentliche Training über mehrere Mini-Batches und Epochen.
Die Loss-Funktion besteht aus zwei Teilen: einem Policy-Loss, der mithilfe des „clipped surrogate
objective“ berechnet wird, und einem Value-Loss basierend auf dem mittleren quadratischen
Fehler (MSE) zwischen geschätztem und tatsächlichem Wert. Die Kombination
dieser beiden Komponenten ermöglicht es, sowohl die Aktionswahl zu verbessern als auch
eine bessere Einschätzung des zukünftigen Rewards zu erlernen.
Das Training selbst wurde über bis zu 3000 Episoden durchgeführt. Ein frühzeitiger Abbruch
ist vorgesehen, wenn der Agent über mehrere Episoden hinweg eine hohe durchschnittliche
Belohnung erzielt. Während des Trainings wurden regelmäßig Videos von den besten Episoden
gespeichert, um den Fortschritt visuell nachzuvollziehen. Das Modell mit der bisher besten
Gesamtleistung wird zudem abgespeichert und für die abschließende Evaluation verwendet.
Die gesamte Entwicklung, einschließlich der Umgebung, des Modells und der Trainingslogik,
wurde vollständig eigenständig in Python mit Unterstützung von PyTorch umgesetzt. Die Trainingsdaten
wurden im Code dokumentiert und sind über ein ö"entliches GitHub-Repository
einsehbar.

## 3 Bewertung und Visualisierung
Zur Bewertung des Trainings wurde der Verlauf der Gesamtbelohnung pro Episode als Zeitreihe
aufgezeichnet. Zusätzlich wurde der gleitende Durchschnitt über zehn Episoden berechnet, um
kurzfristige Ausreißer zu glätten und den allgemeinen Trend besser sichtbar zu machen. Der
Plot zeigt, dass der Agent über weite Teile des Trainings nur sehr geringe Belohnungen erreicht,
was auf eine frühe Phase intensiver Exploration hindeutet. Erst ab Episode 650 lässt sich eine
deutliche Leistungssteigerung beobachten, die sich in einem steilen Anstieg der Rewards ab
etwa Episode 700 niederschlägt. In den letzten Episoden erreicht der Agent schließlich den
maximal definierten Reward von 10000 Punkten.
![Trainingsverlauf](trainingsverlauf.png)
Neben der numerischen Auswertung wurde auch eine visuelle Analyse durchgeführt. Dafür
wurde in jeder fünfzigsten Episode ein Video gespeichert, das den kompletten Ablauf der
jeweiligen Episode zeigt. Diese Videos machen das Verhalten des Agenten direkt nachvollziehbar.
Zu Beginn des Trainings ist deutlich zu erkennen, dass der Agent keine konsistente
Strategie verfolgt und oft schon nach wenigen Frames abstürzt. Mit fortschreitendem Training
wird das Verhalten strukturierter: Der Agent fliegt gezielter, reagiert auf die Position der
Röhren und bewegt sich zunehmend mittig durch die Lücken.
Vor allem das Video des finalen Laufs mit dem besttrainierten Modell belegt, dass der Agent
ein stabiles und kontrolliertes Flugverhalten entwickelt hat. Er passt seine Flaps an die Hindernisse
an und vermeidet sowohl die obere als auch die untere Begrenzung und erreicht eine
Gesamtflugzeit von 46 Minuten. Das Reward-Shaping – insbesondere der zusätzliche Bonus
für das Fliegen nahe der Mitte – wirkt sich dabei sichtbar positiv auf die Flugbahn aus. Die
Kombination aus quantitativer und visueller Analyse liefert ein umfassendes Bild des Lernfortschritts.

## 4 Reflexion und Ausblick
Rückblickend zeigt das Ergebnis, dass der PPO-Agent in der gewählten Umgebung ein stabiles
Verhalten erlernt hat und die Aufgabe erfolgreich lösen kann. Vor allem im späteren Trainingsverlauf
lassen sich deutliche Fortschritte erkennen, was sowohl im Reward-Plot als auch in den
Videosequenzen sichtbar wird. Die maximale Belohnung wurde mehrfach erreicht, was auf eine
grundsätzlich e"ektive Policy hinweist. Gleichzeitig ist erkennbar, dass die Lernkurve lange
Zeit stagniert, was auf einen hohen Explorationsbedarf und einen schwierig zu optimierenden
Zustandsraum hinweist.
Eine zentrale Herausforderung bestand darin, den Agenten überhaupt zu einem sinnvollen
Lernverhalten zu bringen. In den ersten Versuchen blieb die Belohnung dauerhaft sehr niedrig,
da der Agent entweder zu zufällig agierte oder mit einfachen Strategien nicht weit kam. Erst
durch mehrere iterative Verbesserungen – insbesondere beim Design der Reward-Funktion
– konnte ein stabiler Lernfortschritt erzielt werden. Ein wesentlicher Faktor war dabei der
zusätzliche Belohnungsanteil für das möglichst mittige Durchfliegen der Röhre. Dieser kleine,
aber gezielte Anreiz führte dazu, dass der Agent sich besser an die Lücken anpasste und
insgesamt deutlich länger überlebte.
In einer realen Anwendung – etwa bei Steuerung autonomer Systeme mit begrenzter Sicht und
binärer Aktionswahl – wäre ein solches Verhalten nicht direkt übertragbar. Die Flappy-Bird-
Umgebung ist stark vereinfacht und enthält keine Unsicherheiten oder sensorischen Störungen.
Zudem werden visuelle Informationen im Projekt abstrahiert, was eine direkte Anwendbarkeit
im realen Einsatz einschränkt. Dennoch
Alternativ hätte man einen Q-Learning-basierten Agenten, etwa mit Deep Q-Networks (DQN),
verwenden können. Aufgrund des diskreten Aktionsraums wäre DQN grundsätzlich geeignet
gewesen. Allerdings arbeitet DQN mit einer deterministischen Aktionsauswahl und einem
Replay Bu"er, was bei stochastischem Verhalten und kontinuierlichem Zustandsraum zu weniger
stabilen Ergebnissen führen kann. PPO ist in dieser Hinsicht robuster, da es direkt mit
Wahrscheinlichkeitsverteilungen arbeitet und durch Clipping gegen zu große Policy-Updates
abgesichert ist.
Eine weitere Option wäre Advantage Actor-Critic (A2C) gewesen. Dieses Verfahren basiert auf
denselben Prinzipien wie PPO, verwendet jedoch keine Clipping-Methode und neigt deshalb
eher zu instabilem Training. PPO stellt eine konsequente Weiterentwicklung dar und war
daher für dieses Projekt die bevorzugte Wahl.
Ein anderer Ansatz hätte darin bestanden, statt eines abstrakten Zustandsvektors direkt auf
Bilddaten zu arbeiten und diese mittels Convolutional Neural Networks (CNNs) zu verarbeiten.
Dies hätte allerdings den Rechenaufwand stark erhöht und war für die einfache Geometrie
und klar strukturierte Umgebung nicht notwendig, da die relevanten Informationen bereits
numerisch vorlagen.
Trotz einiger Hürden im Entwicklungsprozess war das Projekt insgesamt sehr lehrreich. Besonders
die eigenständige Gestaltung der Umgebung und die schrittweise Optimierung des
Trainings haben mein Verständnis für Reinforcement Learning auf praktischer Ebene deutlich
vertieft.
