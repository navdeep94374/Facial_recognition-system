
import face_recognition
import cv2
import numpy as np
import csv
from datetime import datetime

#capture webcam
Video_capture=cv2.VideoCapture(0)

#load known faces
navi_image=face_recognition.load_image_file("faces/navi.JPG")
karan_image=face_recognition.load_image_file("faces/karan.JPG")

#convert image encoding
navi_endcoding=face_recognition.face_encodings(navi_image)[0]
karan_endcoding=face_recognition.face_encodings(karan_image)[0]

known_face_encodings=[navi_endcoding,karan_endcoding]
known_face_names=["Navi","Karan"]

# list of all students
students=known_face_names.copy()

face_locations=[]
face_encodings=[]

#get the current date and time
now=datetime.now()
current_date=now.strftime("%Y-%m-%d")

f=open(f"{current_date}.csv-","w+",newline="")
lnwriter=csv.writer(f)
while(True):
    _, frame=Video_capture.read()
    small_frame=cv2.resize(frame,(0,0),fx=0.25,fy=0.25)
    rgb_small_frame=cv2.cvtColor(small_frame,cv2.COLOR_BGR2RGB)

    #recognise faces
    face_locations=face_recognition.face_locations( rgb_small_frame)
    face_encodings=face_recognition.face_encodings( rgb_small_frame,face_locations)

    for face_encoding in face_encodings:
        #match the faces...
        matches=face_recognition.compare_faces(known_face_encodings,face_encoding)

        #how much similar...
        face_distance=face_recognition.face_distance(known_face_encodings,face_encoding)

        best_match_index=np.argmin(face_distance)

        if(matches[best_match_index]):
            name=known_face_names[best_match_index]
        #Add the text if a person is present
        if name in known_face_names:
            font=cv2.FONT_HERSHEY_SIMPLEX
            bottomLeftCornerOfText=(10,100)
            fontScale=1.5
            fontColor=(255,0,0)
            thickness=3
            lineType=2

            cv2.putText(frame,name + " Present ", bottomLeftCornerOfText,font,fontScale,fontColor,thickness,lineType) 

            if name in students:
                students.remove(name)
                current_time=now.strftime("%H-%M-%S")
                lnwriter.writerow([name,current_time])
               

    cv2.imshow("attendence",frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    

video_capture.release()
cv2.destroyAllWindows()
f.close()
