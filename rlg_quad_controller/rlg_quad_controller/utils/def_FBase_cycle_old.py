## I want to have an Hybrid limit cycle dynamic that is: vanderpol like in the stance phase; free fall in the flight phase.
#Vorrei partire con solo il vanderlike per capire come ottenere salto in funzione dell'altezza richiesta

#questo sara' poi  il riferimento da seguire

#c'e' da capire quando effettuare lo switching delle fasi qui nel riferimento. Per ora dovrei fare il caso ideale e dimostrare che si cade su un ciclo limite.

#dire che caso ideale e' con parametri di landing dati da lorenzo! ... quindi altezza di 0.18? No via-g.... e attterrare la gamba vera lo deve fare nel punto in cui atterra il modello, che e' noto
#e ricordiamo che lo switching della gamba vera si ha dalla cinematica diretta

# bisogna capire se ci puo essere un ciclo limite all,altezza desiderata e staccandosi da terra a tale altezza ( e non sono sicuro che quella di lorenzo vada bene)

#sembra che io mi stacchi quando a>-g !!! ecco la condizione...ok

#qui definiamo la sola funzione, di la la usiamo:

def FBase_cycle(t, X, h):  #the real parameter is the height 
    x, y = X # x is pos; y is dot_x
    
    #param:
    m=1.75 # kg
    g=9.81 #m/s^2
    
    #scelta k:
    k=g*m*12  #direi che massima estensione la fisso a 0.20 ... tipo lore
    #coeff mu proporzionale a k
    #mu=0.1  #param of vanderpol
    #mu=0 #provo intanto con solo molla
    #k=m*10
    mu=k*0.5
    
    N=- k/m*x - mu/m*(x**2-0.0125)*y -g  #forces pushing from the ground
    
    a=-g
    if x<0 :
        #print('volo con x=',x)
        a=N  #assumo g compensata...giusto per vedere
    dxdt = y
    dydt = a
    #print('a:',a)
    return [dxdt, dydt]

### STESSA FUNZIONE MA CON PARAM. DA SETTARE


def FBase_cycle_var_old(t, X_, h,m=1.75*3 ):  #the real parameter is the height 
    
    #I try to expand the variable to reduce uncertain:
    scale=10
    X=X_/scale
    
    x, y = X # x is pos; y is dot_x
    
    #param:
    g=9.81 #m/s^2
    
    #scelta k:
    k=g*m*12
    mu=k*0.5
    #gamma=h/8.18 - (h-0.147)/20            #perche 0.147 e' valore su cui e' stato trovato 8.18
    #print('gamma:',gamma, ' - h:',h)
    
    gamma= -0.0064*h**2 + 0.0645*h +0.0087  #piu o meno ok tra h=0.06 e h=0.26
    
    N=- k/m*x - mu/m*(x**2-gamma)*y -g  #forces pushing from the ground
    
    a=-g
    if x<0 :
        #print('volo con x=',x)
        a=N  #assumo g compensata...giusto per vedere
    dxdt = y*scale
    dydt = a*scale
    #print('a:',a)
    return [dxdt, dydt]

def FBase_cycle_var(t, X, h,m=1.75*3 ):  #the real parameter is the height 
    
    x, y = X # x is pos; y is dot_x
    
    #param:
    g=9.81 #m/s^2
    
    #scelta k:
    k=g*m*12
    mu=k*0.5
    #gamma=h/8.18 - (h-0.147)/20            #perche 0.147 e' valore su cui e' stato trovato 8.18
    #print('gamma:',gamma, ' - h:',h)
    
    gamma= -0.0064*h**2 + 0.0645*h +0.0087  #piu o meno ok tra h=0.06 e h=0.26
    
    N=- k/m*x - mu/m*(x**2-gamma)*y -g  #forces pushing from the ground
    
    a=-g
    if x<0 :
        #print('volo con x=',x)
        a=N  #assumo g compensata...giusto per vedere
    dxdt = y
    dydt = a
    #print('a:',a)
    return [dxdt, dydt]

def Caduta_gravi(t, X,m=1.75*3 ):  #the real parameter is the height 
    
    x, y = X # x is pos; y is dot_x
    
    #param:
    g=9.81 #m/s^2
    a=-g
    dxdt = y
    dydt = a
    #print('a:',a)
    return [dxdt, dydt]

### nuova al variare di mu

### voglio fare in modo di diminuire il potere del KER:
def FBase_cycle_var_Faster(t, X, h,m=1.75,mu_scale =0.5):  #the real parameter is the height 
    
    x, y = X # x is pos; y is dot_x
    
    #param:
    g=9.81 #m/s^2
    
    #scelta k:
    k=g*m*12
    mu=k*mu_scale
    #gamma=h/8.18 - (h-0.147)/20            #perche 0.147 e' valore su cui e' stato trovato 8.18
    #print('gamma:',gamma, ' - h:',h)
    
    gamma= -0.0064*h**2 + 0.0645*h +0.0087  #piu o meno ok tra h=0.06 e h=0.26
    
    N=- k/m*x - mu/m*(x**2-gamma)*y -g  #forces pushing from the ground
    
    a=-g
    if x<0 :
        #print('volo con x=',x)
        a=N  #assumo g compensata...giusto per vedere
    dxdt = y
    dydt = a
    #print('a:',a)
    return [dxdt, dydt]


#versione rallentata, perche andavo troppo veloce

def FBase_cycle_var_Slowly(t, X, h,m=1.75*3,mu_scale =0.5):  #the real parameter is the height 
    
    scale_t=0.00  #half slower...but just for the stance phase
    x, y = X # x is pos; y is dot_x
    print('la scala est:',scale_t)
    #param:
    g=9.81 #m/s^2
    
    #scelta k:
    k=g*m*12
    mu=k*mu_scale
    #gamma=h/8.18 - (h-0.147)/20            #perche 0.147 e' valore su cui e' stato trovato 8.18
    #print('gamma:',gamma, ' - h:',h)
    
    gamma= -0.0064*h**2 + 0.0645*h +0.0087  #piu o meno ok tra h=0.06 e h=0.26 ... DA RIFARE PERCHE ORA MASSA E' AGGIORNATA
    
    N=(-k/m*x - mu/m*(x**2-gamma)*y -g)*scale_t  #forces pushing from the ground
    
    a=-g
    dxdt = y
    if x<0 :
        #print('volo con x=',x)
        a=N  #assumo g compensata...giusto per vedere
        dxdt = y*scale_t
    
    dydt = a
    #print('a:',a)
    return [dxdt, dydt]



