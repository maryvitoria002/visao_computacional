import cv2

#carregar a imagem
imagem = cv2.imread('./Images/car.jpg')

#Transformar em preto e branco

imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)


detector_carro = cv2.CascadeClassifier('./Cascades/cars.xml')

deteccoes = detector_carro.detectMultiScale(imagem_cinza, scaleFactor=1.03, minNeighbors=5)

for x, y, w, h in deteccoes:
    cv2.rectangle(imagem, (x,y), (x+w, y+h), (3,233,4), 2)


cv2.imshow('Imagem', imagem)
cv2.waitKey(0)  # Espera uma tecla