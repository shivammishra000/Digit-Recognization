import cv2
import numpy as np
from keras.models import load_model

# load_model -> load the pretrained model
model = load_model('models/mnistCNN.keras')

# y_pred -> Contains the model's prediction probabilities
def get_numbers(y_pred):
    # number -> class index, per -> prediction probability fo that class
    for number, per in enumerate(y_pred[0]):
        if per != 0:
            final_number = str(int(number))
            per = round((per * 2), 2)
            # final_number -> predicted digit as a string
            # per -> processed confidence value
            return final_number, per
        
video = cv2.VideoCapture(0)
# 0 -> default wecam isOpened() -> check is the camera opened successfully
if(video.isOpened()):
    while True:
        # reads one image(frame) from webcam
        # check is True if the frame was captured
        # img contains the captured image as a numpy array
        check, img = video.read()
        if not check or img is None:
            print("Failed to capture frame")
            break
        img2 = img.copy()
        img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img_gau = cv2.GaussianBlur(img_gray, (5, 5), 0)
        #cv2.threshold() converts the grayscale image into a black-and-white image.
        ret, thresh = cv2.threshold(img_gau, 80, 255, cv2.THRESH_BINARY_INV)

        # kernal -> 5*5 matrix unint8 -> unsigned integer
        kernel = np.ones((5, 5), np.uint8)

        # Applies dilation to the binary image thresh. makes white object thicker
        dilation = cv2.dilate(thresh, kernel, iterations=1)

        edged = cv2.Canny(dilation, 50, 250)

        # findContours() tries to locate the outline around that digit.
        # cv2.RETR_EXTERNAL -> only retrives the outermost contours
        # cv2.CHAIN_APPROX_SIMPLE -> compresses contour points to save memory
        contours, hierachy = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        num_str = ''
        per = ''
        if len(contours) > 0:

            # find the objects appear with the largest area
            # if several object appear in the image, the largest one is assumed to be the handwritten digit
            contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(contour) > 2500:

                # finds the smallest rectangle enclosing the contour
                # x -> left coordinate, y -> top coordinate, w -> width, h -> height
                x, y, w, h = cv2.boundingRect(contour)

                # Draw a rectangle (x, y) -> top-left corner, bottom-right corner, color, 3 line thickness
                cv2.rectangle(img2, (x, y), (x + w, y + h), (255, 0, 255), 3)

                new_img = thresh[y:y + h, x:x + w]
                new_img2 = cv2.resize(new_img, (28, 28))
                im2arr = np.array(new_img2)
                im2arr = im2arr.reshape(1,28,28,1)
                y_pred = model.predict(im2arr)

                num,per = get_numbers(y_pred)
                num_str = '['+str(num) +']'

        y_p = f"Predicted Value is: {num_str} ({per})"
        cv2.putText(img2, y_p, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow("Frame", img2)
        cv2.imshow("Contours Frame", thresh)

        key = cv2.waitKey(1)
        if key == 27:
            break

video.release()
cv2.destroyAllWindows()