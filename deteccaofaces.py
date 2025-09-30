import cv2

# Carrega a imagem
imagem = cv2.imread('./Images/people1.jpg')

 
# Redimensiona para um tamanho menor
imagem = cv2.resize(imagem, (800, 600))

#Transforma a imagem em cinza
imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

#Faz a detecção
detector_facial = cv2.CascadeClassifier('.\Cascades\haarcascade_frontalface_default.xml')

deteccoes = detector_facial.detectMultiScale(imagem_cinza)

print(deteccoes)
print (len(deteccoes))

for x,y,w,h in deteccoes:
    cv2.rectangle(imagem, (x,y), (x + w, y + h), (0,255,255), 5)

cv2.imshow('Imagem', imagem)
cv2.waitKey(0)  # Espera uma tecla