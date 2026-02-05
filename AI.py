from sklearn import tree

# Dados: [Peso em gramas, Textura (1 para Lisa, 0 para Irregular)]
features = [[140, 1], [130, 1], [150, 0], [170, 0]]
# Rótulos: 0 para Maçã, 1 para Laranja
labels = [0, 0, 1, 1]

# Escolhendo o modelo (Árvore de Decisão)
clf = tree.DecisionTreeClassifier()

# Treinando a IA
clf = clf.fit(features, labels)

# Pedindo para a IA prever uma fruta de 160g e irregular (0)
resultado = clf.predict([[160, 0]])

print("A IA diz que é uma Laranja!" if resultado == 1 else "A IA diz que é uma Maçã!")
