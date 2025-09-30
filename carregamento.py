import cv2

# Carrega a imagem
imagem = cv2.imread('./Images/people1.jpg')

 
# Redimensiona para um tamanho menor
imagem = cv2.resize(imagem, (800, 600))

# Mostra a imagem
'''
cv2.imshow('Imagem', imagem)
cv2.waitKey(0)  # Espera uma tecla
'''

imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

cv2.imshow('Imagem', imagem_cinza)
cv2.waitKey(0)  # Espera uma tecla