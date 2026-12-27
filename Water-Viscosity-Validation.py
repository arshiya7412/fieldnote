import numpy as np
import matplotlib.pyplot as plt
import io,base64,json
rows=np.array([[10.0, 1306.9], [15.0, 1138.2], [20.0, 1002.0], [25.0, 890.3], [30.0, 797.5], [35.0, 719.5], [40.0, 653.5], [45.0, 596.3], [55.0, 504.2], [60.0, 466.6], [65.0, 433.4], [70.0, 403.9]],dtype=float)
x,y=rows.T
base=[];linear=[];quad=[]
for i in range(len(y)):
    mask=np.arange(len(y))!=i
    base.append(y[mask].mean())
    linear.append(np.polyval(np.polyfit(x[mask],y[mask],1),x[i]))
    quad.append(np.polyval(np.polyfit(x[mask],y[mask],2),x[i]))
errors=[np.mean(np.abs(y-np.array(p))) for p in (base,linear,quad)]
print(json.dumps(errors+linear+quad))
fig,ax=plt.subplots(figsize=(8,4.16),layout='constrained')
ax.plot(x,y,'o-',label='Published original values',color='#155644')
ax.plot(x,linear,'x--',label='Linear leave-one-out',color='#a54c29')
ax.plot(x,quad,'s:',label='Quadratic leave-one-out',color='#678fa5')
ax.set(xlabel='Temperature (°C)',ylabel='Dynamic viscosity (µPa·s)')
ax.legend()
b=io.BytesIO();fig.savefig(b,format='png',dpi=160)
print(base64.b64encode(b.getvalue()).decode())
