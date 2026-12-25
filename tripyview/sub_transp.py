import os
import numpy             as np
import time              as time
import xarray            as xr
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import shapefile         as shp

from .sub_colormap import *
from .sub_mesh     import vec_r2g
from .sub_plot     import *
from .sub_utility  import *
from .sub_transect import calc_transect_zm_mean_chnk

##+___COMPUTE MERIDIONAL HEATFLUX FROOM TRACER ADVECTION TROUGH BINNING_________+
##|                                                                             |
##+_____________________________________________________________________________+
#def calc_mhflx(mesh, data, lat, edge, edge_tri, edge_dxdy_l, edge_dxdy_r):
    ##___________________________________________________________________________
    #vname_list = list(data.keys())
    #vname, vname2 = vname_list[0], vname_list[1]
    
    ##___________________________________________________________________________
    ## Create xarray dataset
    #list_dimname, list_dimsize = ['nlat'], [lat.size]
    
    #data_vars = dict()
    #gattr = data.attrs
    #gattrs['proj'] = 'index+xy'
    #aux_attr  = data[vname].attrs
    #aux_attr['long_name'], aux_attr['units'] = 'Meridional Heat Transport', 'PW'
    #data_vars['mhflx'] = (list_dimname, np.zeros(list_dimsize), aux_attr) 
    ## define coordinates
    #coords    = {'nlat' : (['nlat' ], lat )}
    ## create dataset
    #mhflx     = xr.Dataset(data_vars=data_vars, coords=coords, attrs=gattr)
    #del(data_vars, coords, aux_attr)
    
    ##___________________________________________________________________________
    ## factors for heatflux computation
    #rho0 = 1030 # kg/m^3
    #cp   = 3850 # J/kg/K
    #inPW = 1.0e-15
    
    ##___________________________________________________________________________
    ## coordinates of triangle centroids
    #e_x  = mesh.n_x[mesh.e_i].sum(axis=1)/3.0
    #e_y  = mesh.n_y[mesh.e_i].sum(axis=1)/3.0
    
    ##___________________________________________________________________________
    ## do zonal sum over latitudinal bins 
    #for bini, lat_i in enumerate(lat):
        ## indices of edges crossed by lat_i
        #ind  = ((mesh.n_y[edge[0,:]]-lat_i)*(mesh.n_y[edge[1,:]]-lat_i) < 0.)
        #ind2 =  (mesh.n_y[edge[0,:]] <= lat_i)
        #if not np.any(ind): continue
        
        ##_______________________________________________________________________
        #edge_dxdy_l[:, ind2]=-edge_dxdy_l[:, ind2]
        #edge_dxdy_r[:, ind2]=-edge_dxdy_r[:, ind2]
        
        ##_______________________________________________________________________
        ## here must be a rotation of tu1,tv1; tu2,tv2 dx1,dy1; dx2,dy2 from rot-->geo
        #dx1, dx2 = edge_dxdy_l[0,ind], edge_dxdy_r[0,ind] 
        #dy1, dy2 = edge_dxdy_l[1,ind], edge_dxdy_r[1,ind]
        #tu1, tv1 = data[vname].values[edge_tri[0, ind], :], data[vname2].values[edge_tri[0, ind], :]
        #tu2, tv2 = data[vname].values[edge_tri[1, ind], :], data[vname2].values[edge_tri[1, ind], :]
        
        ## can not rotate them together
        ##tu1, tv1 = vec_r2g(mesh.abg, e_x[edge_tri[0, ind]], e_y[edge_tri[0, ind]], tu1, tv1)
        ##dx1, dy1 = vec_r2g(mesh.abg, e_x[edge_tri[0, ind]], e_y[edge_tri[0, ind]], dx1, dy1)
        ##tu2, tv2 = vec_r2g(mesh.abg, e_x[edge_tri[1, ind]], e_y[edge_tri[1, ind]], tu2, tv2)
        ##dx2, dy2 = vec_r2g(mesh.abg, e_x[edge_tri[1, ind]], e_y[edge_tri[1, ind]], dx2, dy2)
        #tv1, tv2 = tv1.T, tv2.T
        #tu1, tu2 = tu1.T, tu2.T
        ##del(dum, dy1, dy2, tu1, tu2)
        
        ##_______________________________________________________________________
        ## integrate along latitude bin--> int(t*u)dx 
        #tv_dx    = -np.nansum(tu1*dx1 + tu2*dx2 + tv1*dy1 + tv2*dy2, axis=1)
        ##tv_dx    = np.nansum(tv1*np.abs(dx1) + tv2*np.abs(dx2), axis=1)
        
        ##_______________________________________________________________________
        ## integrate vertically --> int()dz
        #mhflx['mhflx'].data[bini] = np.sum(tv_dx * np.abs(mesh.zlev[1:]-mesh.zlev[:-1])) *rho0*cp*inPW
        
        ##_______________________________________________________________________
        #edge_dxdy_l[:, ind2]=-edge_dxdy_l[:, ind2]
        #edge_dxdy_r[:, ind2]=-edge_dxdy_r[:, ind2]
        
    ##___________________________________________________________________________
    #return(mhflx)


##+___COMPUTE MERIDIONAL HEATFLUX FROOM TRACER ADVECTION TROUGH BINNING_________+
##|                                                                             |
##+_____________________________________________________________________________+
#def calc_mhflx_box(mesh, data, box_list, edge, edge_tri, edge_dxdy_l, edge_dxdy_r, 
                   #datat=None, dlat=1.0, do_checkbasin=True, do_buflay=True):
    ##___________________________________________________________________________
    #vname_list = list(data.keys())
    #vname, vname2 = vname_list[0], vname_list[1]
    #u = data[vname].values.T.copy()
    #v = data[vname2].values.T.copy()
    
    ## in case you only wrote out u, v and temp instead of u*temp and v*temp
    #if datat != None: 
        #vnamet = list(datat.keys())[0]
        #temp=datat[vnamet].values.T.copy()
        
    ##___________________________________________________________________________
    ## factors for heatflux computation
    #rho0 = 1030 # kg/m^3
    #cp   = 3850 # J/kg/K
    #inPW = 1.0e-15
    
    ##___________________________________________________________________________
    ## coordinates of triangle centroids
    #e_x  = mesh.n_x[mesh.e_i].sum(axis=1)/3.0
    #e_y  = mesh.n_y[mesh.e_i].sum(axis=1)/3.0
    
    ##___________________________________________________________________________
    ## Loop over boxes
    #list_mhflx=list()
    #for box in box_list:
        #if not isinstance(box, shp.Reader) and not box =='global' and not box==None :
            #if len(box)==2: boxname, box = box[1], box[0]
        #elif isinstance(box, shp.Reader):
            ##boxname = box.shapeName.split('/')[-1].replace('_',' ')
            #boxname = box.shapeName.split('/')[-1]
            #boxname = boxname.split('_')[0].replace('_',' ')
            #print(boxname)
        #elif box =='global':    
            #boxname = 'global'
        
        ##_______________________________________________________________________
        ## compute box mask index for nodes
        ##n_idxin=do_boxmask(mesh,box,do_elem=False)
        #if boxname=='global':
            #n_idxin = np.ones(mesh.n2dn,dtype='bool')
        #else:    
            #e_idxin = do_boxmask(mesh,box,do_elem=True)
            #e_i     = mesh.e_i[e_idxin,:]
            #e_i     = np.unique(e_i.flatten())
            #n_idxin = np.zeros(mesh.n2dn,dtype='bool')
            #n_idxin[e_i]=True
            #del(e_i, e_idxin)
            
        ##_______________________________________________________________________
        ## create meridional bins
        ##lat  = np.arange(np.floor(mesh.n_y[n_idxin].min())-dlat/2, np.ceil(mesh.n_y[n_idxin].max())+dlat/2, dlat)
        #lat  = np.arange(np.ceil(mesh.n_y[n_idxin].min())-dlat/2, np.floor(mesh.n_y[n_idxin].max())+dlat/2, dlat)
 
        ##___________________________________________________________________
        #if do_buflay and boxname!='global':
            ## add a buffer layer of selected triangles --> sometimes it can be be that 
            ## the shapefile is to small in this case boundary triangles might not get 
            ## selected
            #e_idxin = n_idxin[mesh.e_i].max(axis=1)
            #e_i = mesh.e_i[e_idxin,:]
            #e_i = np.unique(e_i.flatten())
            #n_idxin[e_i]=True
            #del(e_i, e_idxin)
 
        ##__________________________________________________________________________
        ## Create xarray dataset
        #list_dimname, list_dimsize = ['lat'], [lat.size]
        #data_vars = dict()
        #gattrs = data.attrs
        #gattrs['proj'] = 'index+xy'
        #aux_attr  = data[vname].attrs
        ##aux_attr['long_name']  = f'{boxname} Meridional Heat Transport'
        ##aux_attr['short_name'] = f'{boxname} Merid. Heat Transp.'
        #aux_attr['long_name']  = f'Meridional Heat Transport'
        #aux_attr['short_name'] = f'Merid. Heat Transp.'
        #aux_attr['boxname'] = boxname
        #aux_attr['units']      = 'PW'
        #data_vars['mhflx'] = (list_dimname, np.zeros(list_dimsize), aux_attr) 
        ## define coordinates
        #coords    = {'lat' : (['lat' ], lat )}
        ## create dataset
        #mhflx     = xr.Dataset(data_vars=data_vars, coords=coords, attrs=gattrs)
        #del(data_vars, coords, aux_attr)
    
        ##___________________________________________________________________________
        ## do zonal sum over latitudinal bins 
        ##n_check= np.zeros(mesh.n2dn,dtype='bool')
        #for bini, lat_i in enumerate(lat):
            ## indices of edges crossed by lat_i
            #if boxname=='global':
                #ind  = ((mesh.n_y[edge[0,:]]-lat_i)*(mesh.n_y[edge[1,:]]-lat_i)<=0.0)
            #else:    
                #ind  = ((mesh.n_y[edge[0,:]]-lat_i)*(mesh.n_y[edge[1,:]]-lat_i)<=0.0) & ((n_idxin[edge[0,:]]==True) | (n_idxin[edge[1,:]]==True))
            #ind2 = (mesh.n_y[edge[0,:]]<=lat_i) # & ((n_idxin[edge[0,:]]==True) | (n_idxin[edge[1,:]]==True))
            #if not np.any(ind): continue
            
            ##print(lat_i, np.sum(ind))
            ##n_check[edge[0, ind]]=True
            ##n_check[edge[1, ind]]=True
            ##_______________________________________________________________________
            #edge_dxdy_l[:, ind2]=-edge_dxdy_l[:, ind2]
            #edge_dxdy_r[:, ind2]=-edge_dxdy_r[:, ind2]
            
            ###_______________________________________________________________________
            #u1 , v1  = u[:, edge_tri[0,ind]], v[:, edge_tri[0,ind]]
            #u2 , v2  = u[:, edge_tri[1,ind]], v[:, edge_tri[1,ind]]
            #ny1, nx1 = edge_dxdy_l[1,ind]   , edge_dxdy_l[0,ind]
            #ny2, nx2 = edge_dxdy_r[1,ind]   , edge_dxdy_r[0,ind]
            
            ###___________________________________________________________________
            ### extra rotation is not necessary !
            ##u1, v1 = vec_r2g(mesh.abg, e_x[edge_tri[0, ind]], e_y[edge_tri[0, ind]], u1.T, v1.T)
            ##u2, v2 = vec_r2g(mesh.abg, e_x[edge_tri[1, ind]], e_y[edge_tri[1, ind]], u2.T, v2.T)
            ##u1, v1 = u1.T, v1.T
            ##u2, v2 = u2.T, v2.T
            ##nx1  , ny1   = vec_r2g(mesh.abg, e_x[edge_tri[0, ind]], e_y[edge_tri[0, ind]], nx1  , ny1)
            ##nx2  , ny2   = vec_r2g(mesh.abg, e_x[edge_tri[1, ind]], e_y[edge_tri[1, ind]], nx2  , ny2)
            
            ##___________________________________________________________________
            #u1dy1, v1dx1=nx1*u1, ny1*v1
            #u2dy2, v2dx2=nx2*u2, ny2*v2
            
            ##___________________________________________________________________
            ## compute u*t, v*t if data wasnt already ut,vt
            #if datat != None: 
                #etemp = (temp[:,edge[0, ind]] + temp[:, edge[1, ind]])*0.5
                #u1dy1, v1dx1 = u1dy1*etemp, v1dx1*etemp
                #u2dy2, v2dx2 = u2dy2*etemp, v2dx2*etemp
                
            ##___________________________________________________________________
            ## integrate along latitudinal bin 
            #u1dy1, v1dx1 = np.nansum(u1dy1,axis=1), np.nansum(v1dx1,axis=1)
            #u2dy2, v2dx2 = np.nansum(u2dy2,axis=1), np.nansum(v2dx2,axis=1)
            #HT=-(u1dy1+v1dx1+u2dy2+v2dx2)
            
            ##_______________________________________________________________________
            ## integrate vertically --> int()dz
            #mhflx['mhflx'].data[bini] = np.sum(np.diff(-mesh.zlev)*HT)*rho0*cp*inPW
            
            ##_______________________________________________________________________
            #edge_dxdy_l[:, ind2]=-edge_dxdy_l[:, ind2]
            #edge_dxdy_r[:, ind2]=-edge_dxdy_r[:, ind2]
        
        ##if do_checkbasin:
            ##from matplotlib.tri import Triangulation
            ##tri = Triangulation(np.hstack((mesh.n_x,mesh.n_xa)), np.hstack((mesh.n_y,mesh.n_ya)), np.vstack((mesh.e_i[mesh.e_pbnd_0,:],mesh.e_ia)))
            ##plt.figure()
            ##plt.triplot(tri, color='k')
            ###if do_onelem:
                ###plt.triplot(tri.x, tri.y, tri.triangles[ np.hstack((idxin[mesh.e_pbnd_0], idxin[mesh.e_pbnd_a])) ,:], color='r')
            ###else:
            ##plt.plot(mesh.n_x[n_check], mesh.n_y[n_check], 'or', linestyle='None', markersize=2)
            ##plt.title('Basin selection')
            ##plt.show()
        
        ##STOP
        ##_______________________________________________________________________
        #if len(box_list)==1: list_mhflx = mhflx
        #else               : list_mhflx.append(mhflx)
        
    ##___________________________________________________________________________
    #return(list_mhflx)



#+___COMPUTE MERIDIONAL HEATFLUX FROM TRACER ADVECTION TROUGH BINNING_________+
#|                                                                             |
#+_____________________________________________________________________________+
def calc_mhflx_box_fast(mesh, data, box_list, dlat=1.0, do_info=True, do_checkbasin=False, 
                        do_compute=False, do_load=True, do_persist=False, do_buflay=True, 
                        do_parallel=False, n_workers=10, 
                        ):
    #___________________________________________________________________________
    vname_list = list(data.keys())
    vnamet = None
    if 'temp' in vname_list:
        vnamet = 'temp'
        vname_list.remove('temp')
    for vi in vname_list:
        if 'u' in vi: vnameu=vi
        if 'v' in vi: vnamev=vi
    #vnameu, vnamev = vname_list[0], vname_list[1]
    
    # save global and local variable attributes
    gattrs = data.attrs
    gattrs['proj'] = 'index+xy'
    vattr = data[vnameu].attrs

    #___________________________________________________________________________
    # factors for heatflux computation
    rho0 = 1030 # kg/m^3
    cp   = 3850 # J/kg/K
    inPW = 1.0e-15
    
    #_______________________________________________________________________
    # define function for longitudinal binning --> should be possible to 
    # parallelize this loop since each lon bin is independent
    def sum_over_latbin(lat_i, data_box, vnameu, vnamev, vnamet):
        #___________________________________________________________________
        # compute which edge is cutted by the binning line along latitude
        # to select the  lat bin cutted edges with where is by far the fastest option
        # compared to using ...
        # idx_latbin  = (  (data.edge_y[0,:]-lat_i)*(data.edge_y[1,:]-lat_i) <= 0.) & \
        #                 )
        # data_lonbin = data.groupby(idx_lonbin)[True]
        # --> groupby is here a factor 5-6 slower than using isel+np.where
        data_latbin = data_box.isel(edg_n=np.where(  
                    (data_box.edge_y[0,:]-lat_i)*(data_box.edge_y[1,:]-lat_i) <= 0.0)[0])
        
        # change direction of edge to make it consistent
        idx_direct = data_latbin.edge_y[0,:]<=lat_i
        data_latbin.edge_dx_lr[:,idx_direct] = -data_latbin.edge_dx_lr[:,idx_direct]
        data_latbin.edge_dy_lr[:,idx_direct] = -data_latbin.edge_dy_lr[:,idx_direct]
        del(idx_direct)
        
        # make sure that value of right boundary triangle is zero when boundary edge 
        data_latbin[vnameu][1, data_latbin.edge_tri[1,:]<0 ,:] = 0.0
        data_latbin[vnamev][1, data_latbin.edge_tri[1,:]<0 ,:] = 0.0
        
        ## compute transport u,v --> u*dx,v*dy
        ## --> this when data_latbin['edge_dx_lr'] &  data_latbin['edge_dy_lr'] is cross-edge norm vector
        #data_latbin[vnameu] = data_latbin[vnameu] * data_latbin['edge_dx_lr'] 
        #data_latbin[vnamev] = data_latbin[vnamev] * data_latbin['edge_dy_lr'] 
        
        # --> this when data_latbin['edge_dx_lr'] &  data_latbin['edge_dy_lr'] is cross-edge vector
        data_latbin['edge_dx_lr'][0,:] = -data_latbin['edge_dx_lr'][0,:] 
        data_latbin['edge_dy_lr'][1,:] = -data_latbin['edge_dy_lr'][1,:] 
        data_latbin[vnameu] = data_latbin[vnameu] * data_latbin['edge_dy_lr'] 
        data_latbin[vnamev] = data_latbin[vnamev] * data_latbin['edge_dx_lr'] 
        
        # compute u*t, v*t if data wasnt already ut,vt
        if vnamet is not None:
            data_latbin[vnameu] = data_latbin[vnameu]*(data_latbin[vnamet][0,:]+data_latbin[vnamet][1,:])*0.5
            data_latbin[vnamev] = data_latbin[vnamev]*(data_latbin[vnamet][0,:]+data_latbin[vnamet][1,:])*0.5
        
        # multiply with layer thickness
        data_latbin[vnameu] = data_latbin[vnameu] * data_latbin['dz'] 
        data_latbin[vnamev] = data_latbin[vnamev] * data_latbin['dz']
         
        # sum already over vflux contribution from left and right triangle 
        # and over cutted edges 
        data_latbin[vnameu] = data_latbin[vnameu].sum(dim=['n2','edg_n'], skipna=True)
        data_latbin[vnamev] = data_latbin[vnamev].sum(dim=['n2','edg_n'], skipna=True)
        
        # integrate vertically
        data_latbin = data_latbin.sum(dim='nz1', skipna=True) * rho0*cp*inPW*(-1)
            
        return(data_latbin[vnameu] + data_latbin[vnamev])
        
    #___________________________________________________________________________
    # Loop over boxes/regions/shapefiles ...
    list_mhflx=list()
    for box in box_list:
        #_______________________________________________________________________
        if not isinstance(box, shp.Reader):
            if len(box)==2: boxname, box = box[1], box[0]
            if box is None or box=='global': boxname='global'
        else:     
            boxname = os.path.basename(box.shapeName)
            boxname = boxname.split('_')[0].replace('_',' ')  
        
        #_______________________________________________________________________
        # select box area
        if box=='global':
            data_box = data
            n_idxin = np.ones(mesh.n2dn,dtype='bool')
        else:     
            #___________________________________________________________________
            # compute box mask index for nodes
            #  --> sometimes it can be be that the shapefile is to small in this case 
            #  boundary triangles might not get selected therefore we if any node
            #  points of an edge triangle is within the shapefile
            e_idxin = do_boxmask(mesh,box,do_elem=True)
            e_i     = mesh.e_i[e_idxin,:]
            e_i     = np.unique(e_i.flatten())
            n_idxin = np.zeros(mesh.n2dn,dtype='bool')
            n_idxin[e_i]=True
            n_idxin_b = n_idxin.copy()
            del(e_i, e_idxin)
            if do_buflay:
                # add a buffer layer of selected triangles --> sometimes it can be be that 
                # the shapefile is to small in this case boundary triangles might not get 
                # selected. Therefor extend the selection of edges 
                e_idxin = n_idxin[mesh.e_i].max(axis=1)
                e_i = mesh.e_i[e_idxin,:]
                e_i = np.unique(e_i.flatten())
                n_idxin_b[e_i]=True
                del(e_i, e_idxin)
            idx_IN   = n_idxin_b[data.edges].any(axis=0)
            data_box = data.isel({'edg_n':idx_IN})
            #___________________________________________________________________
            if do_checkbasin:
                from matplotlib.tri import Triangulation
                tri = Triangulation(np.hstack((mesh.n_x,mesh.n_xa)), np.hstack((mesh.n_y,mesh.n_ya)), np.vstack((mesh.e_i[mesh.e_pbnd_0,:],mesh.e_ia)))
                plt.figure()
                ax = plt.gca()
                plt.triplot(tri, color='k')
                plt.plot(data_box.edge_x[0,:], data_box.edge_y[0,:], '*r', linestyle='None', markersize=1)
                plt.plot(data_box.edge_x[1,:], data_box.edge_y[1,:], '*r', linestyle='None', markersize=1)
                plt.title('Basin selection')
                plt.show()
            
        #_______________________________________________________________________
        # do zonal sum over latitudinal bins 
        lat_min  = np.ceil( mesh.n_y[n_idxin].min())  
        lat_max  = np.floor(mesh.n_y[n_idxin].max())
        lat      = np.arange(lat_min+dlat/2, lat_max-dlat/2, dlat )
        
        #_______________________________________________________________________
        # Create xarray dataset
        list_dimname, list_dimsize = ['nlat'], [lat.size]
        data_vars = dict()
        # define variable attributes 
        vattr['long_name' ] = f'Meridional Heat Transport'
        vattr['short_name'] = f'Merid. Heat Transp.'
        vattr['boxname'   ] = boxname
        vattr['units'     ] = 'PW'
        # define data_vars dict, coordinate dict, as well as list of dimension name 
        # and size 
        data_vars, coords, dim_n, dim_s,  = dict(), dict(), list(), list()
        if 'time' in list(data_box.dims): dim_n.append('time')
        dim_n.append('lat'); 
        for dim_ni in dim_n:
            if   dim_ni=='time': dim_s.append(data_box.sizes['time']); coords['time' ]=(['time'], data_box['time'].data ) 
            elif dim_ni=='lat' : dim_s.append(lat.size          ); coords['lat'  ]=(['lat' ], lat          ) 
        data_vars['mhflx'] = (dim_n, np.zeros(dim_s, dtype='float32')*np.nan, vattr) 
        # create dataset
        mhflx     = xr.Dataset(data_vars=data_vars, coords=coords, attrs=gattrs)
        del(data_vars, coords, dim_n, dim_s, lat)
        
        #_______________________________________________________________________
        # do serial loop over bins
        if not do_parallel:
            ts = ts1 = clock.time()
            if do_info: print('\n ___loop over latitudinal bins___'+'_'*90, end='\n')
            for iy, lat_i in enumerate(mhflx.lat):
                #_______________________________________________________________
                if do_info: print('{:+06.1f}|'.format(lat_i), end='')
                if np.mod(iy+1,15)==0 and do_info:
                    print(' > time: {:2.1f} sec.'.format((clock.time()-ts1)), end='\n')
                    ts1 = clock.time()
                if 'time' in data_box.dims: mhflx['mhflx'][:,iy] = sum_over_latbin(lat_i, data_box, vnameu, vnamev, vnamet)
                else                      : mhflx['mhflx'][  iy] = sum_over_latbin(lat_i, data_box, vnameu, vnamev, vnamet)       
        
        # do parallel loop over bins        
        else:
            ts = ts1 = clock.time()
            if do_info: print('\n ___parallel loop over latitudinal bins___'+'_'*1, end='\n')
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=n_workers)(delayed(sum_over_latbin)(lat_i, data_box, vnameu, vnamev, vnamet) for lat_i in mhflx.lat)
            if 'time' in data_box.dims: mhflx['mhflx'][:,:] = xr.concat(results, dim='lat').transpose('time','lat')
            else                      : mhflx['mhflx'][  :] = xr.concat(results, dim='lat')
     
        #_______________________________________________________________________
        if do_compute: mhflx = mhflx.compute()
        if do_load   : mhflx = mhflx.load()
        if do_persist: mhflx = mhflx.persist()
        
        #_______________________________________________________________________
        if len(box_list)==1: list_mhflx = mhflx
        else               : list_mhflx.append(mhflx)
        
        #_______________________________________________________________________
        del(mhflx)
        
    #___________________________________________________________________________
    return(list_mhflx)


#+___COMPUTE MERIDIONAL HEATFLUX FROOM TRACER ADVECTION TROUGH BINNING_________+
#|                                                                             |
#+_____________________________________________________________________________+
def calc_mhflx_box_fast_lessmem(mesh, data, datat, mdiag, box_list, dlat=1.0, do_info=True, do_checkbasin=False, 
                        do_compute=False, do_load=True, do_persist=False, do_buflay=True, 
                        do_parallel=False, n_workers=10, 
                        ):
    #___________________________________________________________________________
    vname_list = list(data.keys())
    vnamet = None
    if 'temp' in vname_list:
        vnamet = 'temp'
        vname_list.remove('temp')
    for vi in vname_list:
        if 'u' in vi: vnameu=vi
        if 'v' in vi: vnamev=vi
    #vnameu, vnamev = vname_list[0], vname_list[1]
    
    # save global and local variable attributes
    gattr = data.attrs
    gattr['proj'] = 'index+xy'
    vattr = data[vnameu].attrs

    #___________________________________________________________________________
    # factors for heatflux computation
    rho0 = 1030 # kg/m^3
    cp   = 3850 # J/kg/K
    inPW = 1.0e-15
    
    #_______________________________________________________________________
    # define function for longitudinal binning --> should be possible to 
    # parallelize this loop since each lon bin is independent
    def sum_over_latbin(lat_i, mdiag, data, datat):
        #___________________________________________________________________
        # compute which edge is cutted by the binning line along latitude
        # to select the  lat bin cutted edges with where is by far the fastest option
        # compared to using ...
        # idx_latbin  = (  (data.edge_y[0,:]-lat_i)*(data.edge_y[1,:]-lat_i) <= 0.) & \
        #                 )
        # data_lonbin = data.groupby(idx_lonbin)[True]
        # --> groupby is here a factor 5-6 slower than using isel+np.where
        mdiag_latbin = mdiag.isel(edg_n=np.where(  
                    (mdiag.edge_y[0,:]-lat_i)*(mdiag.edge_y[1,:]-lat_i) <= 0.0)[0])
        
        # change direction of edge to make it consistent
        idx_direct = mdiag_latbin.edge_y[0,:]<=lat_i
        mdiag_latbin.edge_dx_lr[:,idx_direct] = -mdiag_latbin.edge_dx_lr[:,idx_direct]
        mdiag_latbin.edge_dy_lr[:,idx_direct] = -mdiag_latbin.edge_dy_lr[:,idx_direct]
        del(idx_direct)
        
        # make sure that value of right boundary triangle is zero when boundary edge 
        # --> if velocities, or tu, tv are defined on elements
        if 'elem' in data.dims:
            data_latbin   = data.isel(elem=mdiag_latbin.edge_tri)
            list_vname    = list(data_latbin.keys())
            vnameu, vnamv = list_vname[0], list_vname[1]
            data_latbin[vnameu][1, mdiag_latbin.edge_tri[1,:]<0 ,:] = 0.0
            data_latbin[vnamev][1, mdiag_latbin.edge_tri[1,:]<0 ,:] = 0.0
            
            # compute transport u,v --> u*dx,v*dy
            # --> this when mdiag_latbin['edge_dx_lr'] &  mdiag_latbin['edge_dy_lr'] is cross-edge norm vector
            #data_latbin[vnameu] = data_latbin[vnameu] * mdiag_latbin['edge_dx_lr'] 
            #data_latbin[vnamev] = data_latbin[vnamev] * mdiag_latbin['edge_dy_lr']
            
            # --> this when mdiag_latbin['edge_dx_lr'] &  mdiag_latbin['edge_dy_lr'] is cross-edge vector
            # transform unit --> norm vector
            mdiag_latbin['edge_dx_lr'][0,:] = -mdiag_latbin['edge_dx_lr'][0,:] 
            mdiag_latbin['edge_dy_lr'][1,:] = -mdiag_latbin['edge_dy_lr'][1,:] 
            data_latbin[vnameu] = data_latbin[vnameu] * mdiag_latbin['edge_dy_lr'] 
            data_latbin[vnamev] = data_latbin[vnamev] * mdiag_latbin['edge_dx_lr'] 
            
            # compute u*t, v*t if data wasnt already ut,vt
            if datat is not None:
                datat_latbin = datat.isel(nod2=mdiag_latbin.edges)
                vnamet       = list(datat_latbin.keys())[0]
                data_latbin[vnameu] = data_latbin[vnameu]*(datat_latbin[vnamet][0,:]+datat_latbin[vnamet][1,:])*0.5
                data_latbin[vnamev] = data_latbin[vnamev]*(datat_latbin[vnamet][0,:]+datat_latbin[vnamet][1,:])*0.5
                del(datat_latbin)
                
        # --> if velocities or tu, tv are defined on nodes
        elif 'nod2' in data.dims:
            data_latbin = data.isel(nod2=mdiag_latbin.edges)
            list_vname    = list(data_latbin.keys())
            vnameu, vnamv = list_vname[0], list_vname[1]
            
            # compute u*t, v*t if data wasnt already ut,vt
            if datat is not None:
                datat_latbin = datat.isel(nod2=mdiag_latbin.edges)
                vnamet       = list(datat_latbin.keys())[0]
                data_latbin[vnameu] = data_latbin[vnameu] * datat_latbin[vnamet]
                data_latbin[vnamev] = data_latbin[vnamev] * datat_latbin[vnamet]
            
            # --> this when mdiag_latbin['edge_dx_lr'] &  mdiag_latbin['edge_dy_lr'] is cross-edge norm vector
            #data_latbin[vnameu] = (data_latbin[vnameu][0,:]+data_latbin[vnameu][1,:])*0.5 * mdiag_latbin['edge_dx_lr']
            #data_latbin[vnamev] = (data_latbin[vnamev][0,:]+data_latbin[vnamev][1,:])*0.5 * mdiag_latbin['edge_dy_lr']
            
            # --> this when mdiag_latbin['edge_dx_lr'] &  mdiag_latbin['edge_dy_lr'] is cross-edge vector
            # transform unit --> norm vector
            mdiag_latbin['edge_dx_lr'][0,:] = -mdiag_latbin['edge_dx_lr'][0,:] 
            mdiag_latbin['edge_dy_lr'][1,:] = -mdiag_latbin['edge_dy_lr'][1,:] 
            data_latbin[vnameu] = (data_latbin[vnameu][0,:]+data_latbin[vnameu][1,:])*0.5 * mdiag_latbin['edge_dy_lr']
            data_latbin[vnamev] = (data_latbin[vnamev][0,:]+data_latbin[vnamev][1,:])*0.5 * mdiag_latbin['edge_dx_lr']
            
        # multiply with layer thickness
        data_latbin[vnameu] = data_latbin[vnameu] * data_latbin['dz'] 
        data_latbin[vnamev] = data_latbin[vnamev] * data_latbin['dz']
            
        # sum already over vflux contribution from left and right triangle 
        # and over cutted edges 
        data_latbin[vnameu] = data_latbin[vnameu].sum(dim=['n2','edg_n'], skipna=True)
        data_latbin[vnamev] = data_latbin[vnamev].sum(dim=['n2','edg_n'], skipna=True)
        
        # integrate vertically
        data_latbin = data_latbin.sum(dim='nz1', skipna=True) * rho0*cp*inPW*(-1)
            
        return(data_latbin[vnameu] + data_latbin[vnamev])
        
    #___________________________________________________________________________
    # Loop over boxes/regions/shapefiles ...
    list_mhflx=list()
    for box in box_list:
        #_______________________________________________________________________
        if not isinstance(box, shp.Reader):
            if len(box)==2: boxname, box = box[1], box[0]
            if box is None or box=='global': boxname='global'
        else:     
            boxname = os.path.basename(box.shapeName)
            boxname = boxname.split('_')[0].replace('_',' ')  
        
        #_______________________________________________________________________
        # select box area
        datat_box = None
        if box=='global':
            mdiag_box = mdiag
            n_idxin = np.ones(mesh.n2dn,dtype='bool')
        else:     
            #___________________________________________________________________
            # compute box mask index for nodes
            #  --> sometimes it can be be that the shapefile is to small in this case 
            #  boundary triangles might not get selected therefore we if any node
            #  points of an edge triangle is within the shapefile
            e_idxin = do_boxmask(mesh,box,do_elem=True)
            e_i     = mesh.e_i[e_idxin,:]
            e_i     = np.unique(e_i.flatten())
            n_idxin = np.zeros(mesh.n2dn,dtype='bool')
            n_idxin[e_i]=True
            n_idxin_b = n_idxin.copy()
            del(e_i, e_idxin)
            if do_buflay:
                # add a buffer layer of selected triangles --> sometimes it can be be that 
                # the shapefile is to small in this case boundary triangles might not get 
                # selected. Therefor extend the selection of edges 
                e_idxin = n_idxin[mesh.e_i].max(axis=1)
                e_i = mesh.e_i[e_idxin,:]
                e_i = np.unique(e_i.flatten())
                n_idxin_b[e_i]=True
                del(e_i, e_idxin)
            idx_IN   = n_idxin_b[mdiag.edges].any(axis=0)
            mdiag_box = mdiag.isel({'edg_n':idx_IN})
            #___________________________________________________________________
            if do_checkbasin:
                from matplotlib.tri import Triangulation
                tri = Triangulation(np.hstack((mesh.n_x,mesh.n_xa)), np.hstack((mesh.n_y,mesh.n_ya)), np.vstack((mesh.e_i[mesh.e_pbnd_0,:],mesh.e_ia)))
                plt.figure()
                ax = plt.gca()
                plt.triplot(tri, color='k')
                plt.plot(data_box.edge_x[0,:], data_box.edge_y[0,:], '*r', linestyle='None', markersize=1)
                plt.plot(data_box.edge_x[1,:], data_box.edge_y[1,:], '*r', linestyle='None', markersize=1)
                plt.title('Basin selection')
                plt.show()
            
        #_______________________________________________________________________
        # do zonal sum over latitudinal bins 
        lat_min  = np.ceil( mesh.n_y[n_idxin].min())  
        lat_max  = np.floor(mesh.n_y[n_idxin].max())
        lat      = np.arange(lat_min+dlat/2, lat_max-dlat/2, dlat )
        
        #_______________________________________________________________________
        # Create xarray dataset
        list_dimname, list_dimsize = ['nlat'], [lat.size]
        data_vars = dict()
        # define variable attributes 
        vattr['long_name' ] = f'Meridional Heat Transport'
        vattr['short_name'] = f'Merid. Heat Transp.'
        vattr['boxname'   ] = boxname
        vattr['units'     ] = 'PW'
        # define data_vars dict, coordinate dict, as well as list of dimension name 
        # and size 
        data_vars, coords, dim_n, dim_s,  = dict(), dict(), list(), list()
        if 'time' in list(data.dims): dim_n.append('time')
        dim_n.append('lat'); 
        for dim_ni in dim_n:
            if   dim_ni=='time': dim_s.append(data.sizes['time']); coords['time' ]=(['time'], data['time'].data ) 
            elif dim_ni=='lat' : dim_s.append(lat.size          ); coords['lat'  ]=(['lat' ], lat          ) 
        data_vars['mhflx'] = (dim_n, np.zeros(dim_s, dtype='float32')*np.nan, vattr) 
        # create dataset
        mhflx     = xr.Dataset(data_vars=data_vars, coords=coords, attrs=gattr)
        del(data_vars, coords, dim_n, dim_s, lat)
        
        #_______________________________________________________________________
        # do serial loop over bins
        if not do_parallel:
            ts = ts1 = clock.time()
            if do_info: print('\n ___loop over latitudinal bins___'+'_'*90, end='\n')
            for iy, lat_i in enumerate(mhflx.lat):
                #_______________________________________________________________
                if do_info: print('{:+06.1f}|'.format(lat_i), end='')
                if np.mod(iy+1,15)==0 and do_info:
                    print(' > time: {:2.1f} sec.'.format((clock.time()-ts1)), end='\n')
                    ts1 = clock.time()
                if 'time' in data.dims: mhflx['mhflx'][:,iy] = sum_over_latbin(lat_i, mdiag_box, data, datat)
                else                  : mhflx['mhflx'][  iy] = sum_over_latbin(lat_i, mdiag_box, data, datat)       
        
        # do parallel loop over bins        
        else:
            ts = ts1 = clock.time()
            if do_info: print('\n ___parallel loop over latitudinal bins___'+'_'*1, end='\n')
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=n_workers)(delayed(sum_over_latbin)(lat_i, mdiag_box, data, datat) for lat_i in mhflx.lat)
            if 'time' in data.dims: mhflx['mhflx'][:,:] = xr.concat(results, dim='lat').transpose('time','lat')
            else                  : mhflx['mhflx'][  :] = xr.concat(results, dim='lat')
     
        #_______________________________________________________________________
        if do_compute: mhflx = mhflx.compute()
        if do_load   : mhflx = mhflx.load()
        if do_persist: mhflx = mhflx.persist()
        
        #_______________________________________________________________________
        list_mhflx.append(mhflx)
        #if len(box_list)==1: list_mhflx = mhflx
        #else               : list_mhflx.append(mhflx)
        
        #_______________________________________________________________________
        del(mhflx)
        
    #___________________________________________________________________________
    return(list_mhflx)



#+___COMPUTE MERIDIONAL HEATFLUX FROOM TRACER ADVECTION TROUGH BINNING_________+
#|                                                                             |
#+_____________________________________________________________________________+
def calc_mhflx_box_dask(mesh, data_edge           , 
                        box_list                  , 
                        do_parallel               , 
                        parallel_nprc             , 
                        do_lonlat     = 'edge_y'  , 
                        dlonlat       = 1.0       ,
                        do_onelem     = True      ,
                        do_checkbasin = False     , 
                        do_info       = True      , 
                        do_buflay     = True      , 
                        client        = None      ,
                        do_persist    = True      ,
                        ):
    #___________________________________________________________________________
    vname_list = list(data_edge.data_vars)
    vnamet = None
    if 'temp' in vname_list:
        vnamet = 'temp'
        vname_list.remove('temp')
    for vi in vname_list:
        if 'u' in vi: vnameu=vi
        if 'v' in vi: vnamev=vi
    #vnameu, vnamev = vname_list[0], vname_list[1]
    
    # save global and local variable attributes
    gattr = data_edge.attrs
    if 'time' in data_edge.dims: gattr['proj'] = 'index+xy+time'
    else                       : gattr['proj'] = 'index+xy'
    vattr = data_edge[vnameu].attrs

    #___________________________________________________________________________
    # factors for heatflux computation
    rho0 = 1030 # kg/m^3
    cp   = 3850 # J/kg/K
    inPW = 1.0e-15
    
    #___________________________________________________________________________
    # Loop over boxes/regions/shapefiles ...
    dimn_h, dimn_v = 'edg_n', 'nz1'
    list_mhflx=list()
    for box in box_list:
        #_______________________________________________________________________
        if not isinstance(box, shp.Reader):
            if   len(box)==2: boxname, box = box[1], box[0]
            elif len(box)==4 and boxname==None: boxname = '[{:03.2f}...{:03.2f}°E, {:03.2f}...{:03.2f}°N]'.format(box[0],box[1],box[2],box[3])
            if box is None or box=='global': boxname='global'
        else:     
            # if we do the box polygon selection in paralel, i cant give into the 
            # box selection routine the Read shapefile handle since its not pickable
            # therfore i need to extract the shapefile polygon points before throwing it into 
            # the do_boxmask_dask routine 
            boxname = os.path.basename(box.shapeName).replace('_',' ')  
            shape_data = [shape.points for shape in box.shapes()]  # Extract raw data
            box = MultiPolygon([Polygon(shape) for shape in shape_data])
        
        #_______________________________________________________________________
        # select box area
        datat_box = None
        #_______________________________________________________________________
        # compute  mask index to select index region 
        #if box != 'global': 
            ##idxin=xr.DataArray(do_boxmask(mesh, box, do_elem=do_elem), dims=dimn_h)
            #idxin = da.map_blocks(  do_boxmask_dask,
                                    #data_edge['edge_x'].isel(n2=0).data,
                                    #data_edge['edge_y'].isel(n2=0).data,
                                    #None,
                                    #box,
                                    #dtype=bool).compute()
            #idxin1 = da.map_blocks(  do_boxmask_dask,
                                    #data_edge['edge_x'].isel(n2=1).data,
                                    #data_edge['edge_y'].isel(n2=1).data,
                                    #None,
                                    #box,
                                    #dtype=bool).compute()
            #idxin = idxin | idxin1 # ---> we can not index whit a dask array 
            #idxin = idxin.compute() # ---> we can not index whit a dask array 
        #else:
            #idxin = None
            
        #_______________________________________________________________________
        # select box area
        if box=='global':
            idxin = None
        else:     
            #___________________________________________________________________
            # compute box mask index for nodes
            #  --> sometimes it can be be that the shapefile is to small in this case 
            #  boundary triangles might not get selected therefore we if any node
            #  points of an edge triangle is within the shapefile
            #e_idxin = do_boxmask(mesh,box,do_elem=True)
            # (do_boxmask_dask returns a numpy mask, np.asarray keeps this robust)
            e_idxin = np.asarray(do_boxmask_dask(mesh.n_x[mesh.e_i].sum(axis=1)/3.0,
                                      mesh.n_y[mesh.e_i].sum(axis=1)/3.0,
                                      np.isin(np.arange(0, mesh.n2de, dtype='int32'), mesh.e_pbnd_1), 
                                      box))
            e_idxin = e_idxin
            
            e_i     = mesh.e_i[e_idxin,:]
            e_i     = np.unique(e_i.flatten())
            n_idxin = np.zeros(mesh.n2dn,dtype='bool')
            n_idxin[e_i]=True
            n_idxin_b = n_idxin.copy()
            del(e_i, e_idxin)
            if do_buflay:
                # add a buffer layer of selected triangles --> sometimes it can be be that 
                # the shapefile is to small in this case boundary triangles might not get 
                # selected. Therefor extend the selection of edges 
                e_idxin = n_idxin[mesh.e_i].max(axis=1)
                e_i = mesh.e_i[e_idxin,:]
                e_i = np.unique(e_i.flatten())
                n_idxin_b[e_i]=True
                del(e_i, e_idxin)
            idxin   = n_idxin_b[data_edge.edges].any(axis=0)
            #___________________________________________________________________    
         
        #_______________________________________________________________________
        # select index region from data
        if box != 'global': data_edg_box = data_edge.sel({dimn_h:idxin})
        else              : data_edg_box = data_edge
        
        #_______________________________________________________________________
        if do_checkbasin and idxin is not None:
            from matplotlib.tri import Triangulation
            tri = Triangulation(np.hstack((mesh.n_x,mesh.n_xa)), np.hstack((mesh.n_y,mesh.n_ya)), np.vstack((mesh.e_i[mesh.e_pbnd_0,:],mesh.e_ia)))
            plt.figure()
            ax = plt.gca()
            plt.triplot(tri, color='k')
            plt.plot(data_edg_box.edge_x[0,:], data_edg_box.edge_y[0,:], '*r', linestyle='None', markersize=1)
            plt.plot(data_edg_box.edge_x[1,:], data_edg_box.edge_y[1,:], '*r', linestyle='None', markersize=1)
            plt.title('Basin selection')
            plt.show()
        
        #_______________________________________________________________________
        # determine/adapt actual chunksize
        nchunk = 1
        if do_parallel and isinstance(data_edg_box[vnameu].data, da.Array)==True :
            nchunk = len(data_edg_box.chunks[dimn_h])
            print(' --> nchunk=', nchunk, end='')   
            
            # after all the time and depth operation after the loading there will 
            # be worker who have no chunk piece to work on  --> therfore we need
            # to rechunk make sure the workload is distributed between all 
            # availabel worker equally         
            if nchunk<parallel_nprc*0.75:
                print(f' --> rechunk: {nchunk}', end='')
                rechunk_dict = dict({dimn_h: np.ceil(data_edg_box.sizes[dimn_h]/(parallel_nprc)).astype('int'), 'n2':-1})
                if 'nz1'  in data_edg_box.dims: rechunk_dict.update({dimn_v:-1})
                if 'time' in data_edg_box.dims: rechunk_dict.update({'time':-1})
                data_edg_box = data_edg_box.chunk(rechunk_dict)
                nchunk       = len(data_edg_box.chunks[dimn_h])
                print(f' -> {nchunk}', end='')    
                if 'time' not in data_edg_box.dims: print('')
        
        #_______________________________________________________________________
        # create zonal/meridional bins
        lonlat_min    = float(np.ceil(  data_edg_box[ do_lonlat ].min().compute()))
        lonlat_max    = float(np.floor( data_edg_box[ do_lonlat ].max().compute()))
        #lonlat_bins   = np.arange(lonlat_min, lonlat_max+dlonlat/2, dlonlat)
        lonlat_bins   = np.arange(lonlat_min+dlonlat*1.5, lonlat_max, dlonlat)
        nlonlat       = len(lonlat_bins)
        
        #_______________________________________________________________________
        if do_persist: data_edg_box = data_edg_box.persist()
        #display(data_edg_box)
    
        #_______________________________________________________________________
         # Determine ntime and drop_axis
        ntime = data_edg_box.sizes['time'] if 'time' in data_edg_box.dims else 1

        if 'nz1' in data_edg_box.dims:
            drop_axis    = [0, 1, 2] if 'time' in data_edg_box.dims else [0, 1]
            dz_slice     = (None, None, slice(None), None)        if 'time' in data_edg_box.dims else (None, slice(None), None)
            chunk_slices = (slice(None), None, None, slice(None)) if 'time' in data_edg_box.dims else (slice(None), None, slice(None))
        else:
            drop_axis    = [0, 1] if 'time' in data_edg_box.dims else [0]
            dz_slice     = None  # `dz` is not used in this case
            chunk_slices = (slice(None), None, slice(None))       if 'time' in data_edg_box.dims else (slice(None), slice(None))
        
        # make sure that the input variables all have the same dimensionality by inserting 
        # dummy 1 dimension 
        #     n2        ntime nz    nedge  
        # (slice(None), None, None, slice(None)) = ...[:, None, None, :]
        #     n2        ntime nedge  
        # (slice(None), None, slice(None)) = ...[:, None, :]
        chnk_edxy = data_edg_box[do_lonlat   ].data[chunk_slices]
        chnk_tri  = data_edg_box['edge_tri'  ].data[chunk_slices]
        chnk_dx   = data_edg_box['edge_dx_lr'].data[chunk_slices]
        chnk_dy   = data_edg_box['edge_dy_lr'].data[chunk_slices]
        chnk_dz   = data_edg_box['dz'        ].data[dz_slice] if dz_slice else None
        
        chnk_u    = data_edg_box[vnameu].data
        chnk_v    = data_edg_box[vnamev].data
        chnk_t    = data_edg_box[vnamet].data if vnamet is not None else None
        
        if isinstance(chnk_u, da.Array):
            bin_hflx = da.map_blocks(calc_mhflx_box_chnk       ,
                                    lonlat_bins                ,   # mean bin definitions
                                    chnk_edxy                  ,   # lon/lat edge coordinates
                                    chnk_tri                   ,   
                                    chnk_dx, chnk_dy, chnk_dz  ,
                                    chnk_u, chnk_v, chnk_t     ,   
                                    do_onelem                  ,  
                                    dtype     = np.float32     ,   # Tuple dtype
                                    drop_axis = drop_axis      ,   # drop dim nz1
                                    chunks    = (2*ntime*nlonlat, ) # Output shape
                                    )
            #___________________________________________________________________
            # reshape axis over chunks 
            if 'time' in data_edge.dims:
                bin_hflx = bin_hflx.reshape((nchunk, 2, ntime, nlonlat))
            else: 
                bin_hflx = bin_hflx.reshape((nchunk, 2, nlonlat))
                
            #___________________________________________________________________
            # do dask axis reduction across chunks dimension
            bin_hflx = da.reduction(bin_hflx,                   
                                    chunk     = lambda x, axis=None, keepdims=None: x,  # Updated to handle axis and keepdims
                                    aggregate = np.sum,
                                    dtype     = np.float32,
                                    axis      = 0,
                                    ).compute()# Create xarray dataset
            if client is not None: client.rebalance()
            
        else:
            bin_hflx = calc_mhflx_box_chnk(lonlat_bins, chnk_edxy, chnk_tri,   # area weight
                                        chnk_dx, chnk_dy, chnk_dz  ,
                                        chnk_u, chnk_v, chnk_t     ,   # data chunk piece
                                        do_onelem)
            if 'time' in data_edge.dims:
                bin_hflx = bin_hflx.reshape((2, ntime, nlonlat))
            else: 
                bin_hflx = bin_hflx.reshape((2, nlonlat))
                
                
        #_______________________________________________________________________
        # convert zeros to nan values via counter
        with np.errstate(divide='ignore', invalid='ignore'):
            bin_hflx = np.where(bin_hflx[1]>0, bin_hflx[0], np.nan)
        
        #_______________________________________________________________________
        if   do_lonlat == 'edge_x': whichmean = 'zonal'
        elif do_lonlat == 'edge_y': whichmean = 'meridional'
        # int(bin_hflx)le attributes 
        vattr['long_name' ] = '{} heat transport'.format(whichmean)
        vattr['short_name'] = '{} heat transport'.format(whichmean)
        vattr['boxname'   ] = boxname
        vattr['units'     ] = 'PW'
        # define data_vars dict, coordinate dict, as well as list of dimension name 
        # and size 
        data_vars, coords, dim_n, dim_s,  = dict(), dict(), list(), list()
        if 'time' in data_edge.dims: dim_n.append('time')
        dim_n.append('lat')
        for dim_ni in dim_n:
            if   dim_ni=='time': dim_s.append(data_edg_box.sizes['time']); coords['time' ]=(['time'], data_edg_box['time'].data) 
            elif dim_ni=='lat' : dim_s.append(lonlat_bins.size       ); coords['lat'  ]=(['lat' ], lonlat_bins) 
        data_vars['mhflx'] = (dim_n, bin_hflx, vattr) 
        # create dataset
        mhflx     = xr.Dataset(data_vars=data_vars, coords=coords, attrs=gattr)
        del(data_vars, coords, dim_n, dim_s)
        
        #_______________________________________________________________________
        list_mhflx.append(mhflx)
        del(mhflx)
        
    #___________________________________________________________________________
    return(list_mhflx)



def calc_mhflx_box_chnk(lonlat_bins                , 
                        chnk_edxy                     ,   # lon/lat nod2 coordinates
                        chnk_tri                   ,   # area weight
                        chnk_dx, chnk_dy, chnk_dz  ,   # if elem is pbnd element
                        chnk_u, chnk_v, chnk_t     ,   
                        do_onelem):
    
    #___________________________________________________________________________
    # factors for heatflux computation
    rho0 = 1030 # kg/m^3
    cp   = 3850 # J/kg/K
    inPW = 1.0e-15
    
    #___________________________________________________________________________
    if   np.ndim(chnk_u) == 4: 
        chnk_edxy = chnk_edxy[:, 0, 0, :]
        chnk_tri  = chnk_tri[ :, 0, 0, :]
        n2, ntime, nlev, ned = chnk_u.shape
        # expand everything to 4d (n2, ntime, nz1, edg_n) but now ntime=1
        #                n2          ntime        nz           nedge 
        #               [:         , :          , None       , :          ]
        chunk_slices = (slice(None), slice(None), slice(None), slice(None))
        
    elif np.ndim(chnk_u) == 3: 
        chnk_edxy = chnk_edxy[:, 0, :]
        chnk_tri  = chnk_tri[ :, 0, :]
        if chnk_dz is None: # use already depth integrated data
            n2, ntime, ned = chnk_u.shape
            # expand everything to 4d (n2, ntime, nz1, edg_n) but now ntime=1
            #                n2          ntime        nz    nedge 
            #               [:         , :          , None, :          ]
            chunk_slices = (slice(None), slice(None), None, slice(None))
            
        else: 
            ntime     = 1
            # expand everything to 4d (n2, ntime, nz1, edg_n) but now ntime=1
            #                n2          ntime nz           nedge 
            #               [:         , None, :          , :          ]
            chunk_slices = (slice(None), None, slice(None), slice(None))
    
    elif np.ndim(chnk_u) == 2: 
        ntime     = 1
        # expand everything to 4d (n2, ntime, nz1, edg_n) but now ntime=1
        #                n2          ntime nz    nedge 
        #               [:         , None, None, :          ]
        chunk_slices = (slice(None), None, None, slice(None))
        
    # make everything 4d by creater dummy dimension of size=1    
    chnk_dx   = chnk_dx[chunk_slices]
    chnk_dy   = chnk_dy[chunk_slices]
    chnk_u    = chnk_u[ chunk_slices]
    chnk_v    = chnk_v[ chunk_slices]
    if chnk_t is not None: chnk_t = chnk_t[chunk_slices]
    
    #___________________________________________________________________________
    # only needthe additional dimension at the point where the function is started
    binned_hflx = np.zeros((2, ntime, len(lonlat_bins)), dtype=np.float32)
    
    #___________________________________________________________________
    # compute which edge is cutted by the binning line along latitude
    # to select the  lat bin cutted edges with where is by far the fastest option
    # compared to using ...
    # use here vectorized/broadcast approach 
    # Fully vectorized boolean mask (shape: N_bins × edg_n)
    #mask = (chnk_edxy[0, None, :]-lonlat_bins[:, None]) * (chnk_edxy[1, None, :]-lonlat_bins[:, None]) <= 0
    #idx_lonlatbin = [np.where(mask[0,i])[0] for i in range(len(lonlat_bins))]
    #for ii, idx_cut in enumerate(idx_lonlatbin): 
    for ii, lonlat_i in enumerate(lonlat_bins):    
        #select cutted edges 
        #idx_cut = np.where( (((chnk_edxy[0, 0, :]-lonlat_i)*(chnk_edxy[1, 0, :]-lonlat_i) <= 0.0) & (np.abs(chnk_x[0,0,:]-chnk_x[1,0,:])<180*1.5)) )[0]
        idx_cut = np.where( ((chnk_edxy[0, :]-lonlat_i)*(chnk_edxy[1, :]-lonlat_i) <= 0.0) )[0]
        if len(idx_cut)==0: continue
    
        # limit to cutted edges 
        chnk_dx_cut = chnk_dx[ :, :, :, idx_cut]
        chnk_dy_cut = chnk_dy[ :, :, :, idx_cut]
        chnk_u_cut  = chnk_u[  :, :, :, idx_cut]
        chnk_v_cut  = chnk_v[  :, :, :, idx_cut]
        if chnk_t is not None: chnk_t_cut  = chnk_t[:, :, :, idx_cut]
        
        #import matplotlib.pyplot as plt
        #plt.figure()
        #plt.plot([-180, 180], [lonlat_i, lonlat_i], '-k', marker='o')
        #plt.plot(chnk_x[:,0,idx_cut],chnk_edxy[:,0,idx_cut], '-')
        
        # change direction of edge to make it consistent
        idx_direct = chnk_edxy[0, idx_cut]<=lonlat_bins[ii]
        chnk_dx_cut[:, :, :, idx_direct] = -chnk_dx_cut[:, :, :, idx_direct]
        chnk_dy_cut[:, :, :, idx_direct] = -chnk_dy_cut[:, :, :, idx_direct]
        del(idx_direct)
        
        # transform cross-edge vector --> norm vector
        chnk_dx_cut[0,:] = -chnk_dx_cut[0, :] 
        chnk_dy_cut[1,:] = -chnk_dy_cut[1, :]
        
        # --> if velocities or u, v are defined on elements    
        if do_onelem:
            # make sure that value of right boundary triangle is zero when boundary edge 
            # --> if velocities, or tu, tv are defined on elements
            chnk_u_cut[1, :, :, chnk_tri[1, idx_cut]<0] = 0.0
            chnk_v_cut[1, :, :, chnk_tri[1, idx_cut]<0] = 0.0
            
            # compute volume transport
            chnk_u_cut = (chnk_u_cut*chnk_dy_cut) + (chnk_v_cut*chnk_dx_cut) 
            del(chnk_v_cut, chnk_dx_cut, chnk_dy_cut)
            
            # compute u*t, v*t if data wasnt already ut,vt
            if chnk_t is not None:
                chnk_u_cut = chnk_u_cut*(chnk_t_cut[0, :, :, :]+chnk_t_cut[1, :, :, :])*0.5
                del(chnk_t_cut)
                
        # --> if velocities or tu, tv are defined on nodes
        else:
            # compute u*t, v*t if data wasnt already ut,vt
            if chnk_t is not None:
                chnk_u_cut = chnk_u_cut*chnk_t_cut
                chnk_v_cut = chnk_v_cut*chnk_t_cut
                del(chnk_t_cut)
            
            # --> this when mdiag_latbin['edge_dx_lr'] &  mdiag_latbin['edge_dy_lr'] is cross-edge vector
            # transform unit --> norm vector
            chnk_u_cut = ((chnk_u_cut[0, :, :, :]+chnk_u_cut[1, :, :, :])*0.5*chnk_dy_cut + 
                          (chnk_v_cut[0, :, :, :]+chnk_v_cut[1, :, :, :])*0.5*chnk_dx_cut)
            del(chnk_v_cut)
            
        # multiply with d
        if chnk_dz is not None: chnk_u_cut = chnk_u_cut*chnk_dz
        
        # sum over everything
        binned_hflx[0,:, ii] = np.nansum(chnk_u_cut, axis=(0, 2, 3)) * rho0*cp*inPW*(-1) # sum n2
        binned_hflx[1,:, ii] = len(idx_cut)
        del(chnk_u_cut)
        
    return(binned_hflx.flatten())
    


#+___COMPUTE ZONAL HEATFLUX FROOM TRACER ADVECTION TROUGH BINNING______________+
#|                                                                             |
#+_____________________________________________________________________________+
def calc_zhflx_box_fast_lessmem(mesh, data, datat, mdiag, box_list, dlon=1.0, do_info=True, do_checkbasin=False, 
                        do_compute=False, do_load=True, do_persist=False, do_buflay=True, 
                        do_parallel=False, n_workers=10, 
                        ):
    #___________________________________________________________________________
    vname_list = list(data.keys())
    vnamet = None
    if 'temp' in vname_list:
        vnamet = 'temp'
        vname_list.remove('temp')
    for vi in vname_list:
        if 'u' in vi: vnameu=vi
        if 'v' in vi: vnamev=vi
    #vnameu, vnamev = vname_list[0], vname_list[1]
    
    # save global and local variable attributes
    gattr = data.attrs
    gattr['proj'] = 'index+xy'
    vattr = data[vnameu].attrs

    #___________________________________________________________________________
    # factors for heatflux computation
    rho0 = 1030 # kg/m^3
    cp   = 3850 # J/kg/K
    inPW = 1.0e-15
    
    #_______________________________________________________________________
    # define function for longitudinal binning --> should be possible to 
    # parallelize this loop since each lon bin is independent
    def sum_over_lonbin(lon_i, mdiag, data, datat):
        #___________________________________________________________________
        # compute which edge is cutted by the binning line along latitude
        # to select the  lat bin cutted edges with where is by far the fastest option
        # compared to using ...
        # idx_latbin  = (  (data.edge_y[0,:]-lat_i)*(data.edge_y[1,:]-lat_i) <= 0.) & \
        #                 )
        # data_lonbin = data.groupby(idx_lonbin)[True]
        # --> groupby is here a factor 5-6 slower than using isel+np.where
        mdiag_lonbin = mdiag.isel(edg_n=np.where(  
                    (mdiag.edge_x[0,:]-lon_i)*(mdiag.edge_x[1,:]-lon_i) <= 0.0)[0])
        
        # change direction of edge to make it consistent
        idx_direct = mdiag_lonbin.edge_x[0,:]<=lon_i
        mdiag_lonbin.edge_dx_lr[:,idx_direct] = -mdiag_lonbin.edge_dx_lr[:,idx_direct]
        mdiag_lonbin.edge_dy_lr[:,idx_direct] = -mdiag_lonbin.edge_dy_lr[:,idx_direct]
        del(idx_direct)
        
        # make sure that value of right boundary triangle is zero when boundary edge 
        # --> if velocities, or tu, tv are defined on elements
        if 'elem' in data.dims:
            data_lonbin   = data.isel(elem=mdiag_lonbin.edge_tri)
            list_vname    = list(data_lonbin.keys())
            vnameu, vnamv = list_vname[0], list_vname[1]
            data_lonbin[vnameu][1, mdiag_lonbin.edge_tri[1,:]<0 ,:] = 0.0
            data_lonbin[vnamev][1, mdiag_lonbin.edge_tri[1,:]<0 ,:] = 0.0
            
            # compute transport u,v --> u*dx,v*dy
            # --> this when mdiag_latbin['edge_dx_lr'] &  mdiag_latbin['edge_dy_lr'] is cross-edge norm vector
            #data_lonbin[vnameu] = data_lonbin[vnameu] * mdiag_lonbin['edge_dx_lr'] 
            #data_lonbin[vnamev] = data_lonbin[vnamev] * mdiag_lonbin['edge_dy_lr'] 
            
            # --> this when mdiag_latbin['edge_dx_lr'] &  mdiag_latbin['edge_dy_lr'] is cross-edge vector
            # transform unit --> norm vector
            mdiag_lonbin['edge_dx_lr'][0,:] = -mdiag_lonbin['edge_dx_lr'][0,:] 
            mdiag_lonbin['edge_dy_lr'][1,:] = -mdiag_lonbin['edge_dy_lr'][1,:] 
            data_lonbin[vnameu] = data_lonbin[vnameu] * mdiag_lonbin['edge_dy_lr'] 
            data_lonbin[vnamev] = data_lonbin[vnamev] * mdiag_lonbin['edge_dx_lr'] 
            
            
            # compute u*t, v*t if data wasnt already ut,vt
            if datat is not None:
                datat_lonbin = datat.isel(nod2=mdiag_lonbin.edges)
                vnamet       = list(datat_lonbin.keys())[0]
                data_lonbin[vnameu] = data_lonbin[vnameu]*(datat_lonbin[vnamet][0,:]+datat_lonbin[vnamet][1,:])*0.5
                data_lonbin[vnamev] = data_lonbin[vnamev]*(datat_lonbin[vnamet][0,:]+datat_lonbin[vnamet][1,:])*0.5
                del(datat_lonbin)
        
         # --> if velocities or tu, tv are defined on nodes
        elif 'nod2' in data.dims:
            data_lonbin   = data.isel(nod2=mdiag_lonbin.edges)
            list_vname    = list(data_lonbin.keys())
            vnameu, vnamv = list_vname[0], list_vname[1]
            
            # compute u*t, v*t if data wasnt already ut,vt
            if datat is not None:
                datat_lonbin = datat.isel(nod2=mdiag_lonbin.edges)
                vnamet       = list(datat_lonbin.keys())[0]
                data_lonbin[vnameu] = data_lonbin[vnameu] * datat_lonbin[vnamet]
                data_lonbin[vnamev] = data_lonbin[vnamev] * datat_lonbin[vnamet]
            
            # --> this when mdiag_latbin['edge_dx_lr'] &  mdiag_latbin['edge_dy_lr'] is cross-edge norm vector
            #data_lonbin[vnameu] = (data_lonbin[vnameu][0,:]+data_lonbin[vnameu][1,:])*0.5 * mdiag_lonbin['edge_dx_lr']
            #data_lonbin[vnamev] = (data_lonbin[vnamev][0,:]+data_lonbin[vnamev][1,:])*0.5 * mdiag_lonbin['edge_dy_lr']
            
             # --> this when mdiag_latbin['edge_dx_lr'] &  mdiag_latbin['edge_dy_lr'] is cross-edge vector
            # transform unit --> norm vector
            mdiag_lonbin['edge_dx_lr'][0,:] = -mdiag_lonbin['edge_dx_lr'][0,:] 
            mdiag_lonbin['edge_dy_lr'][1,:] = -mdiag_lonbin['edge_dy_lr'][1,:] 
            data_lonbin[vnameu] = (data_lonbin[vnameu][0,:]+data_lonbin[vnameu][1,:])*0.5 * mdiag_lonbin['edge_dy_lr']
            data_lonbin[vnamev] = (data_lonbin[vnamev][0,:]+data_lonbin[vnamev][1,:])*0.5 * mdiag_lonbin['edge_dx_lr']
            
        # multiply with layer thickness
        data_lonbin[vnameu] = data_lonbin[vnameu] * data_lonbin['dz'] 
        data_lonbin[vnamev] = data_lonbin[vnamev] * data_lonbin['dz']
         
        # sum already over vflux contribution from left and right triangle 
        # and over cutted edges 
        data_lonbin[vnameu] = data_lonbin[vnameu].sum(dim=['n2','edg_n'], skipna=True)
        data_lonbin[vnamev] = data_lonbin[vnamev].sum(dim=['n2','edg_n'], skipna=True)
        
        # integrate vertically
        data_lonbin = data_lonbin.sum(dim='nz1', skipna=True) * rho0*cp*inPW*(-1)
            
        return(data_lonbin[vnameu] + data_lonbin[vnamev])
        
    #___________________________________________________________________________
    # Loop over boxes/regions/shapefiles ...
    list_mhflx=list()
    for box in box_list:
        #_______________________________________________________________________
        if not isinstance(box, shp.Reader):
            if len(box)==2: boxname, box = box[1], box[0]
            if box is None or box=='global': boxname='global'
        else:     
            boxname = os.path.basename(box.shapeName)
            boxname = boxname.split('_')[0].replace('_',' ')  
        
        #_______________________________________________________________________
        # select box area
        datat_box = None
        if box=='global':
            mdiag_box = mdiag
            n_idxin = np.ones(mesh.n2dn,dtype='bool')
        else:     
            #___________________________________________________________________
            # compute box mask index for nodes
            #  --> sometimes it can be be that the shapefile is to small in this case 
            #  boundary triangles might not get selected therefore we if any node
            #  points of an edge triangle is within the shapefile
            e_idxin = do_boxmask(mesh,box,do_elem=True)
            e_i     = mesh.e_i[e_idxin,:]
            e_i     = np.unique(e_i.flatten())
            n_idxin = np.zeros(mesh.n2dn,dtype='bool')
            n_idxin[e_i]=True
            n_idxin_b = n_idxin.copy()
            del(e_i, e_idxin)
            if do_buflay:
                # add a buffer layer of selected triangles --> sometimes it can be be that 
                # the shapefile is to small in this case boundary triangles might not get 
                # selected. Therefor extend the selection of edges 
                e_idxin = n_idxin[mesh.e_i].max(axis=1)
                e_i = mesh.e_i[e_idxin,:]
                e_i = np.unique(e_i.flatten())
                n_idxin_b[e_i]=True
                del(e_i, e_idxin)
            idx_IN   = n_idxin_b[mdiag.edges].any(axis=0)
            mdiag_box = mdiag.isel({'edg_n':idx_IN})
            #___________________________________________________________________
            if do_checkbasin:
                from matplotlib.tri import Triangulation
                tri = Triangulation(np.hstack((mesh.n_x,mesh.n_xa)), np.hstack((mesh.n_y,mesh.n_ya)), np.vstack((mesh.e_i[mesh.e_pbnd_0,:],mesh.e_ia)))
                plt.figure()
                ax = plt.gca()
                plt.triplot(tri, color='k')
                plt.plot(data_box.edge_x[0,:], data_box.edge_y[0,:], '*r', linestyle='None', markersize=1)
                plt.plot(data_box.edge_x[1,:], data_box.edge_y[1,:], '*r', linestyle='None', markersize=1)
                plt.title('Basin selection')
                plt.show()
            
        #_______________________________________________________________________
        # do zonal sum over latitudinal bins 
        lon_min  = np.ceil( mesh.n_x[n_idxin].min())  
        lon_max  = np.floor(mesh.n_x[n_idxin].max())
        lon      = np.arange(lon_min+dlon/2, lon_max-dlon/2, dlon )
        
        #_______________________________________________________________________
        # Create xarray dataset
        list_dimname, list_dimsize = ['nlon'], [lon.size]
        data_vars = dict()
        # define variable attributes 
        vattr['long_name' ] = f'Zonal Heat Transport'
        vattr['short_name'] = f'Zonal. Heat Transp.'
        vattr['boxname'   ] = boxname
        vattr['units'     ] = 'PW'
        # define data_vars dict, coordinate dict, as well as list of dimension name 
        # and size 
        data_vars, coords, dim_n, dim_s,  = dict(), dict(), list(), list()
        if 'time' in list(data.dims): dim_n.append('time')
        dim_n.append('lon'); 
        for dim_ni in dim_n:
            if   dim_ni=='time': dim_s.append(data.sizes['time']); coords['time' ]=(['time'], data['time'].data ) 
            elif dim_ni=='lon' : dim_s.append(lon.size          ); coords['lon'  ]=(['lon' ], lon          ) 
        data_vars['zhflx'] = (dim_n, np.zeros(dim_s, dtype='float32')*np.nan, vattr) 
        # create dataset
        zhflx     = xr.Dataset(data_vars=data_vars, coords=coords, attrs=gattr)
        del(data_vars, coords, dim_n, dim_s, lon)
        
        #_______________________________________________________________________
        # do serial loop over bins
        if not do_parallel:
            ts = ts1 = clock.time()
            if do_info: print('\n ___loop over longitudinal bins___'+'_'*90, end='\n')
            for ix, lon_i in enumerate(zhflx.lon):
                #_______________________________________________________________
                if do_info: print('{:+06.1f}|'.format(lon_i), end='')
                if np.mod(ix+1,15)==0 and do_info:
                    print(' > time: {:2.1f} sec.'.format((clock.time()-ts1)), end='\n')
                    ts1 = clock.time()
                if 'time' in data.dims: zhflx['zhflx'][:,ix] = sum_over_lonbin(lon_i, mdiag_box, data, datat)
                else                  : zhflx['zhflx'][  ix] = sum_over_lonbin(lon_i, mdiag_box, data, datat)       
        
        # do parallel loop over bins        
        else:
            ts = ts1 = clock.time()
            if do_info: print('\n ___parallel loop over longitudinal bins___'+'_'*1, end='\n')
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=n_workers)(delayed(sum_over_lonbin)(lon_i, mdiag_box, data, datat) for lon_i in zhflx.lon)
            if 'time' in data.dims: zhflx['zhflx'][:,:] = xr.concat(results, dim='lon').transpose('time','lon')
            else                  : zhflx['zhflx'][  :] = xr.concat(results, dim='lon')
     
        #_______________________________________________________________________
        if do_compute: zhflx = zhflx.compute()
        if do_load   : zhflx = zhflx.load()
        if do_persist: zhflx = zhflx.persist()
        
        #_______________________________________________________________________
        list_mhflx.append(zhflx)
        #if len(box_list)==1: list_mhflx = zhflx
        #else               : list_mhflx.append(zhflx)
        
        #_______________________________________________________________________
        del(zhflx)
        
    #___________________________________________________________________________
    return(list_mhflx)



#+___COMPUTE MERIDIONAL HEATFLUX FROOM TRACER ADVECTION TROUGH BINNING_________+
#|                                                                             |
#+_____________________________________________________________________________+
def calc_gmhflx(mesh, data, lat):
    #___________________________________________________________________________
    vname = list(data.keys())[0]
    
    #___________________________________________________________________________
    # Create xarray dataset
    list_dimname, list_dimsize = ['nlat'], [lat.size]
    data_vars = dict()
    gattrs = data.attrs
    gattrs['proj']          = 'index+xy'
    aux_attr  = data[vname].attrs
    aux_attr['long_name'], aux_attr['units'] = 'Global Meridional Heat Transport', 'PW'
    data_vars['gmhflx'] = (list_dimname, np.zeros(list_dimsize), aux_attr) 
    # define coordinates
    coords    = {'nlat' : (['nlat' ], lat )}
    # create dataset
    ghflx     = xr.Dataset(data_vars=data_vars, coords=coords, attrs=gattrs)
    del(data_vars, coords, aux_attr)
    
    #___________________________________________________________________________
    # factors for heatflux computation
    inPW = 1.0e-15
    
    #___________________________________________________________________________
    data[vname] = data[vname]*data['w_A']
    
    #___________________________________________________________________________
    # do zonal sum over latitudinal bins 
    dlat = lat[1]-lat[0]
    lat_i = (( mesh.n_y-lat[0])/dlat ).astype('int')    
    for bini in range(lat_i.min(), lat_i.max()+1):
        # sum over latitudinal bins
        ghflx['gmhflx'].data[bini] = data[vname].isel(nod2=lat_i==bini).sum(dim='nod2')*inPW

    #___________________________________________________________________________    
    # do cumulative sum over latitudes    
    ghflx['gmhflx'] = -ghflx['gmhflx'].cumsum(dim='nlat', skipna=True) 
    
    #___________________________________________________________________________
    return(ghflx)


#+___COMPUTE MERIDIONAL HEATFLUX FROM TRACER ADVECTION TROUGH BINNING_________+
#|                                                                             |
#+_____________________________________________________________________________+
def calc_gmhflx_box(mesh, data, box_list, dlat=1.0, do_info=True, 
                    do_compute=False, do_load=True, do_persist=False, 
                    do_parallel=False, n_workers=10, 
                   ):
    #___________________________________________________________________________
    vname = list(data.keys())[0]
    
    # save global and local variable attributes
    gattrs = data.attrs
    gattrs['proj'] = 'index+xy'
    vattr = data[vname].attrs
    
    # factors for heatflux computation
    inPW = 1.0e-15
    
    if 'nod2' in list(data.dims) : dimh, do_elem = 'nod2', False
    if 'elem' in list(data.dims) : dimh, do_elem = 'elem', True
    
    #___________________________________________________________________________
    # define subroutine for binning over latitudes, allows for parallelisation
    def sum_over_lat(lat_i, lat_bin, data, dimh):
        #_______________________________________________________________________
        # compute which vertice is within the latitudinal bin
        # --> groupby is here a factor 5-6 slower than using isel+np.where
        data_latbin = data.isel({dimh:np.where(lat_bin==lat_i)[0]})
        data_latbin = data_latbin.sum(dim=dimh, skipna=True)
        return(data_latbin)
        
    #___________________________________________________________________________
    # Loop over boxes
    list_gmhflx=list()
    for box in box_list:
        #_______________________________________________________________________
        if not isinstance(box, shp.Reader):
            if len(box)==2: boxname, box = box[1], box[0]
            if box is None or box=='global': boxname='global'
        else:     
            boxname = os.path.basename(box.shapeName).replace('_',' ')  
           
        #_______________________________________________________________________
        # compute  mask index
        idx_IN   = xr.DataArray(do_boxmask(mesh, box, do_elem=do_elem), dims=dimh)#.chunk({dimh:data.chunksizes[dimh]})
        
        #_______________________________________________________________________
        # select box area
        data_box = data.isel({dimh:idx_IN})
        
        #_______________________________________________________________________
        # multiply 2D data with area weight
        data_box = data_box[vname]*data_box['w_A']
        data_box = data_box.load()
        
        #_______________________________________________________________________
        # do zonal sum over latitudinal bins 
        lat_bin  = xr.DataArray(data=np.round(data_box.lat/dlat)*dlat, dims='nod2', name='lat')
        lat      = np.arange(lat_bin.min(), lat_bin.max()+dlat, dlat)
        
        #_______________________________________________________________________
        # Create xarray dataset
        tm1= clock.time()
        # define variable attributes  
        vattr['long_name' ] = f'Meridional Heat Transport'
        vattr['short_name'] = f'Merid. Heat Transp.'
        vattr['boxname'   ] = boxname
        vattr['units'     ] = 'PW'
        # define data_vars dict, coordinate dict, as well as list of dimension name 
        # and size 
        data_vars, coords, dim_n, dim_s,  = dict(), dict(), list(), list()
        if 'time' in list(data.dims): dim_n.append('time')
        dim_n.append('lat'); 
        for dim_ni in dim_n:
            if   dim_ni=='time': dim_s.append(data.sizes['time']); coords['time' ]=(['time'], data['time'].data ) 
            elif dim_ni=='lat' : dim_s.append(lat.size          ); coords['lat'  ]=(['lat' ], lat          ) 
        data_vars['gmhflx'] = (dim_n, np.zeros(dim_s, dtype='float32'), vattr) 
        # create dataset
        gmhflx = xr.Dataset(data_vars=data_vars, coords=coords, attrs=gattrs)
        del(data_vars, coords, dim_n, dim_s, lat)
        
        #___________________________________________________________________________
        # do serial loop over latitudinal bins
        if not do_parallel:
            if do_info: print('\n ___loop over latitudinal bins___'+'_'*90, end='\n')
            for iy, lat_i in enumerate(gmhflx.lat):
                if 'time' in data.dims: gmhflx['gmhflx'][:,iy] = sum_over_lat(lat_i, lat_bin, data_box, dimh)
                else                  : gmhflx['gmhflx'][  iy] = sum_over_lat(lat_i, lat_bin, data_box, dimh)
        
        # do parallel loop over latitudinal bins
        else:
            if do_info: print('\n ___parallel loop over longitudinal bins___'+'_'*1, end='\n')
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=n_workers)(delayed(sum_over_lat)(lat_i, lat_bin, data_box, dimh) for lat_i in gmhflx.lat)
            if 'time' in data.dims: gmhflx['gmhflx'][:,:] = xr.concat(results, dim='lat').transpose('time','lat')
            else                  : gmhflx['gmhflx'][  :] = xr.concat(results, dim='lat')
        del(data_box, lat_bin)
        
        #_______________________________________________________________________
        gmhflx['gmhflx'] = gmhflx['gmhflx'] * inPW
        
        #_______________________________________________________________________
        # do cumulative sum over latitudes    
        gmhflx['gmhflx'] = -gmhflx['gmhflx'].cumsum(dim='lat', skipna=True) 
        
        #___________________________________________________________________________
        if do_compute: gmhflx = gmhflx.compute()
        if do_load   : gmhflx = gmhflx.load()
        if do_persist: gmhflx = gmhflx.persist()
        
        #_______________________________________________________________________
        if len(box_list)==1: list_gmhflx = gmhflx
        else               : list_gmhflx.append(gmhflx)
        
        #_______________________________________________________________________
        del(gmhflx)
        
    #___________________________________________________________________________
    return(list_gmhflx)


#
#
#
#___COMPUTE MERIDIONAL HEATFLUX FROM TRACER ADVECTION TROUGH BINNING____________
def calc_gzmhflx_box_dask(mesh                  , 
                          data                   , 
                          box_list               , 
                          do_parallel            , 
                          parallel_nprc          ,
                          do_lonlat     = 'lat'  ,
                          dlonlat       = 1.0    , 
                          boxname       = None   ,
                          diagpath      = None   , 
                          do_checkbasin = False  , 
                          do_persist    = True   ,
                          do_info       = False  , 
                          chunk_minmb   = 32     ,
                          ):
    #___________________________________________________________________________
    vname = list(data.keys())[0]
    
    # save global and local variable attributes
    gattrs = data.attrs
    gattrs['proj'] = 'index+xy'
    vattr = data[vname].attrs
    
    # factors for heatflux computation
    inPW = 1.0e-15
    
    if 'nod2' in list(data.dims) : dimn_h, do_elem = 'nod2', False
    if 'elem' in list(data.dims) : dimn_h, do_elem = 'elem', True
    
    #___________________________________________________________________________
    # compute lazy input data once before the region loop, otherwise every
    # region recomputes the whole lazy graph (e.g. a time mean read from disk
    # again for every region)
    if do_persist and isinstance(data[vname].data, da.Array): data = data.persist()
    
    #___________________________________________________________________________
    # region masks of all boxes in parallel, all regions in one dask.compute
    # (identical to do_boxmask(mesh, box, do_elem) per box, see do_boxmask_parallel).
    # The box format conversion mirrors the one in the loop below
    box_mask = list()
    for box in box_list:
        if not isinstance(box, shp.Reader) and len(box)==2: box = box[0]
        box_mask.append(box)
    idxin_all = do_boxmask_parallel(mesh, box_mask, do_elem=do_elem)
    del(box_mask)
    
    # prepared (chunked, persisted) full data, created at the first region and
    # reused for all others, see below
    data_box = None
    
    #___________________________________________________________________________
    # Loop over boxes
    list_gmhflx=list()
    for bi, box in enumerate(box_list):
        #_______________________________________________________________________
        if not isinstance(box, shp.Reader):
            if len(box)==2: boxname, box = box[1], box[0]
            if box is None or box=='global': boxname='global'
        else:     
            boxname = os.path.basename(box.shapeName).replace('_',' ')  
           
        #_______________________________________________________________________
        # compute  mask index
        idxin   = xr.DataArray(idxin_all[bi], dims=dimn_h)
        
        #___________________________________________________________________________
        if do_checkbasin:
            from matplotlib.tri import Triangulation
            tri = Triangulation(np.hstack((mesh.n_x,mesh.n_xa)), np.hstack((mesh.n_y,mesh.n_ya)), np.vstack((mesh.e_i[mesh.e_pbnd_0,:],mesh.e_ia)))
            plt.figure()
            plt.triplot(tri, color='k', linewidth=0.1)
            if 'elem' in data.dims:
                plt.triplot(tri.x, tri.y, tri.triangles[ np.hstack((idxin[mesh.e_pbnd_0], idxin[mesh.e_pbnd_a])) ,:], color='r')
            else:
                plt.plot(mesh.n_x[idxin], mesh.n_y[idxin], 'or', linestyle='None', markersize=1)
            plt.title('Basin selection')
            plt.show()
            
        #_______________________________________________________________________
        # The region is NOT cut out of the data anymore (isel copied the selected
        # points for every region). The binning runs over the full data and skips
        # the points outside the region through the exclusion mask that already
        # exists for the periodic boundary elements:
        #
        #   exclude = elem_pbnd | ~idxin     (outside region or pbnd element)
        #
        # The full data are chunked and persisted only once, at the first region,
        # and reused for all others. Same points per bin --> same result up to
        # float32 summation order.
        if data_box is None:
            data_box = data
            #___________________________________________________________________
            # determine/adapt actual chunksize: pieces of at least chunk_minmb MB,
            # at most parallel_nprc pieces (chunk_minmb<=0: always parallel_nprc).
            # Small data stay one task, splitting them costs more dask overhead
            # than the binning itself
            if chunk_minmb>0: nchunk_trgt = int(np.clip(np.floor(data_box[vname].nbytes/(chunk_minmb*1024**2)), 1, parallel_nprc))
            else            : nchunk_trgt = int(parallel_nprc)
            nchunk = 1
            if do_parallel and isinstance(data_box[vname].data, da.Array)==True :
                nchunk = len(data_box.chunks[dimn_h])
                if do_info: print(' --> nchunk=', nchunk)
                if nchunk<nchunk_trgt*0.75:
                    if do_info: print(' --> rechunk array size', end='')
                    data_box = data_box.chunk({dimn_h: np.ceil(data_box.sizes[dimn_h]/(nchunk_trgt)).astype('int')})
                    nchunk = len(data_box.chunks[dimn_h])
                    if do_info: print(' --> nchunk_new=', nchunk)
            
            # in case of climatology data because there i need to make compute() after 
            # interpolation which destroys the chunking so i try to rechunk it
            elif do_parallel and isinstance(data_box[vname].data, da.Array)==False: 
                data_box = data_box.chunk({dimn_h: np.ceil(data_box.sizes[dimn_h]/(nchunk_trgt)).astype('int')}).unify_chunks()
                nchunk = len(data_box.chunks[dimn_h])
                if do_info: print(' --> nchunk_new=', nchunk)
            
            #___________________________________________________________________
            # The centroid position of the periodic boundary triangle causes problems 
            # when determining in which bin they should be --> therefor we kick them out 
            # with this index
            if 'elem_pbnd' not in data_box.coords: 
                data_box = data_box.assign_coords(elem_pbnd=xr.DataArray(np.zeros(data_box[do_lonlat].shape, dtype=bool), dims=data_box[do_lonlat].dims))
                if isinstance(data_box[do_lonlat].data, da.Array)==True: 
                    data_box['elem_pbnd'] = data_box['elem_pbnd'].chunk(data_box[do_lonlat].chunks)
            
            #___________________________________________________________________
            if do_persist: data_box = data_box.persist()
            # lon/lat of all points, to derive the bin range of every region
            lonlat_all = np.asarray(data_box[do_lonlat].values)
        
        #_______________________________________________________________________
        # create zonal/meridional bins, range of the points in the region
        idxin_np      = np.asarray(idxin)
        lonlat_min    = float(np.floor(lonlat_all[idxin_np].min()))
        lonlat_max    = float(np.ceil( lonlat_all[idxin_np].max()))
        lonlat_bins   = np.arange(lonlat_min, lonlat_max+dlonlat/2, dlonlat)
        lonlat        = (lonlat_bins[1:] + lonlat_bins[:-1])*0.5
        nlonlat       = len(lonlat_bins)-1
        
        #_______________________________________________________________________
        # exclusion mask: periodic boundary element or outside the region, chunked
        # like the data along the horizontal dimension
        if isinstance(data_box[vname].data, da.Array):
            idxin_da = da.from_array(idxin_np, chunks=(data_box[vname].chunks[data_box[vname].dims.index(dimn_h)],))
        else:
            idxin_da = idxin_np
        chnk_excl = data_box['elem_pbnd'].data | ~idxin_da
        
        #_______________________________________________________________________
        # Apply zonal area weighted integration
        # its important to use: 
        # all the input to da.map_blocks(calc_transect_zm_mean_chnk... must have the
        # same dimensionality otherwise it wont work. I also hat to use drop_axis = [1] 
        # which drops the chunking along the second dimension only leaving  the 
        # chunking of the first dimension. I also only managed to return the results
        # as a flattened array the attempt to return as a more dimensional matrix
        # failed. THats why i need to use shape afterwards 
        databin_box = da.map_blocks(calc_transect_zm_mean_chnk    ,
                                  lonlat_bins                ,   # mean bin definitions
                                  data_box[do_lonlat  ].data ,   # lon/lat nod2 coordinates
                                  data_box['w_A'      ].data ,   # area weight
                                  chnk_excl                  ,   # pbnd element or outside region
                                  data_box[vname      ].data ,   # data chunk piece
                                  dtype     = np.float32     ,   # Tuple dtype
                                  chunks    = (2*nlonlat, ) # Output shape
                                )
        
        #_______________________________________________________________________
        # reshape axis over chunks 
        databin_box = databin_box.reshape((nchunk, 2, nlonlat))
        
        #_______________________________________________________________________
        # do dask axis reduction across chunks dimension
        databin_box = da.reduction(databin_box,                   
                                 chunk     = lambda x, axis=None, keepdims=None: x,  # Updated to handle axis and keepdims
                                 aggregate = np.sum,
                                 dtype     = np.float32,
                                 axis      = 0,
                                 ).compute()
        
        #_______________________________________________________________________
        # databin_box[0]... contains the area weighted sum
        databin_box = -databin_box[0] * inPW
        
        #_______________________________________________________________________
        # do cumulative sum over latitudes    
        if do_lonlat=='lat':
            databin_box = databin_box.cumsum(axis=0) 
        
        #_______________________________________________________________________
        # Create xarray dataset
        tm1= clock.time()
        # define variable attributes  
        vattr['long_name' ] = f'Meridional Heat Transport'
        vattr['short_name'] = f'Merid. Heat Transp.'
        vattr['boxname'   ] = boxname
        vattr['units'     ] = 'PW'
        # define data_vars dict, coordinate dict, as well as list of dimension name 
        # and size 
        data_vars, coords, dim_n,  = dict(), dict(), list()
        if 'time' in list(data.dims): dim_n.append('time')
        dim_n.append(do_lonlat); 
        for dim_ni in dim_n:
            if   dim_ni=='time': coords['time' ]=(['time'], data['time'].data ) 
            elif dim_ni==do_lonlat : 
                    coords[do_lonlat         ]=([do_lonlat        ], lonlat     )
                    coords[do_lonlat+'_bnd'  ]=([do_lonlat+'_bnd' ], lonlat_bins) 
        data_vars['gmhflx'] = (dim_n, databin_box, vattr) 
        # create dataset
        gmhflx = xr.Dataset(data_vars=data_vars, coords=coords, attrs=gattrs)
        del(data_vars, coords, dim_n, lonlat_bins, lonlat)
        
        #_______________________________________________________________________
        if len(box_list)==1: list_gmhflx = gmhflx
        else               : list_gmhflx.append(gmhflx)
        
        #_______________________________________________________________________
        del(gmhflx)
        
    #___________________________________________________________________________
    return(list_gmhflx)




##+___COMPUTE HORIZONTAL BAROTROPIC STREAM FUNCTION TROUGH BINNING______________+
##|                                                                             |
##+_____________________________________________________________________________+
#def calc_hbarstreamf(mesh, data, lon, lat, edge, edge_tri, edge_dxdy_l, edge_dxdy_r):
    
    ##___________________________________________________________________________
    #vname_list = list(data.keys())
    #vname, vname2 = vname_list[0], vname_list[1]
    
    ##___________________________________________________________________________
    ## Create xarray dataset
    #list_dimname, list_dimsize = ['nlon','nlat'], [lon.size, lat.size]
    
    #data_vars = dict()
    #aux_attr  = data[vname].attrs
    #aux_attr['long_name'], aux_attr['units'] = 'Horizontal. Barotropic \n Streamfunction', 'Sv'
    #aux_attr['short_name']= 'Horiz. Barotr. Streamf.'
    #data_vars['hbstreamf'] = (list_dimname, np.zeros(list_dimsize), aux_attr) 
    ## define coordinates
    #coords    = {'lon' : (['nlon' ], lon ), 'lat' : (['nlat' ], lat ), }
    
    ## create dataset
    #hbstreamf = xr.Dataset(data_vars=data_vars, coords=coords, attrs=data.attrs)
    #del(data_vars, coords, aux_attr)
    
    ##___________________________________________________________________________
    ## factors for heatflux computation
    #inSv = 1.0e-6
    ##mask = np.zeros((list_dimsize))
    
    ##___________________________________________________________________________
    ## loop over longitudinal bins 
    #for ix, lon_i in enumerate(lon):
        #ind  = ((mesh.n_x[edge[0,:]]-lon_i)*(mesh.n_x[edge[1,:]]-lon_i) <= 0.) & (abs(mesh.n_x[edge[0,:]]-lon_i)<50.) & (abs(mesh.n_x[edge[1,:]]-lon_i)<50.)
        #ind2 =  (mesh.n_x[edge[0,:]] <= lon_i)
            
        ##_______________________________________________________________________
        #edge_dxdy_l[:, ind2]=-edge_dxdy_l[:, ind2]
        #edge_dxdy_r[:, ind2]=-edge_dxdy_r[:, ind2]
        
        ##_______________________________________________________________________
        #u1dxl = (edge_dxdy_l[0,ind] * data[vname ].values[edge_tri[0,ind],:].T)
        #v1dyl = (edge_dxdy_l[1,ind] * data[vname2].values[edge_tri[0,ind],:].T)
        #u2dxr = (edge_dxdy_r[0,ind] * data[vname ].values[edge_tri[1,ind],:].T)
        #v2dyr = (edge_dxdy_r[1,ind] * data[vname2].values[edge_tri[1,ind],:].T)
        #AUX   =-(u1dxl+v1dyl+u2dxr+v2dyr)*inSv
        #del(u1dxl, v1dyl, u2dxr, v2dyr)
        
        ##_______________________________________________________________________
        ## loop over latitudinal bins 
        #for iy in range(0, lat.size-1):
            #iind=(mesh.n_y[edge[:,ind]].mean(axis=0)>lat[iy]) & (mesh.n_y[edge[:,ind]].mean(axis=0)<=lat[iy+1])
            #hbstreamf['hbstreamf'].data[ix, iy] = np.nansum(np.diff(-mesh.zlev)*np.nansum(AUX[:,iind],axis=1))
            ##if not np.any(iind): continue
            ##mask[ix,iy] = 1
            
        ##_______________________________________________________________________
        #edge_dxdy_l[:, ind2]=-edge_dxdy_l[:, ind2]
        #edge_dxdy_r[:, ind2]=-edge_dxdy_r[:, ind2]
        #del(ind, ind2)
        
    ##___________________________________________________________________________
    #hbstreamf['hbstreamf'] =-hbstreamf['hbstreamf'].cumsum(dim='nlat', skipna=True)#+150.0 
    #hbstreamf['hbstreamf'] = hbstreamf['hbstreamf'].transpose()
    #hbstreamf['hbstreamf'].data = hbstreamf['hbstreamf'].data-hbstreamf['hbstreamf'].data[-1,:]
    
    ## impose periodic boundary condition
    #hbstreamf['hbstreamf'].data[:,-1] = hbstreamf['hbstreamf'].data[:,-2]
    #hbstreamf['hbstreamf'].data[:,0] = hbstreamf['hbstreamf'].data[:,1]
    ##mask[-1,:] = mask[0,:]
    
    ## set land sea mask 
    ##hbstreamf['hbstreamf'].data[mask.T==0] = np.nan
    
    ##del(mask)
    ##___________________________________________________________________________
    #return(hbstreamf)



#+___COMPUTE HORIZONTAL BAROTROPIC STREAM FUNCTION TROUGH BINNING______________+
#|                                                                             |
#+_____________________________________________________________________________+
# try to take full advantage of xarray and dask
def calc_hbarstreamf_fast(mesh, data, lon, lat, do_info=True, do_parallel=True, n_workers=10):
    
    #___________________________________________________________________________
    # Create xarray dataset for hor. bar. streamf
    vname, vname2 = 'u', 'v'
    
    # define variable attributes    
    data_attr              = data[vname].attrs
    data_attr['long_name' ]= 'Horizontal. Barotropic \n Streamfunction'
    data_attr['short_name']= 'Horiz. Barotr. Streamf.'
    data_attr['units'     ]= 'Sv'
    
    # define variable 
    data_vars              = dict()
    dims                   = ['nlat', 'nlon']
    dims_size              = [lat.size-1, lon.size-1]
    data_vars['hbstreamf'] = (dims, np.zeros(dims_size, dtype='float32'), data_attr) 
    
    # define coordinates
    lon, lat = lon.astype('float32'), lat.astype('float32')
    coords    = {'lon' : (['nlon' ], (lon[1:]+lon[:-1])/2 ), 
                 'lat' : (['nlat' ], (lat[1:]+lat[:-1])/2 ), }
    
    # create dataset
    hbstreamf = xr.Dataset(data_vars=data_vars, coords=coords, attrs=data.attrs)
    del(data_vars, coords, data_attr)
    
    #___________________________________________________________________________
    # factors for volume flux computation
    inSv = 1.0e-6
    
    #___________________________________________________________________________
    # define function for longitudinal binning --> should be possible to parallelize
    # this loop since each lon bin is independent
    def hbstrfbin_over_lon(lon_i, lat, data):
        #_______________________________________________________________________
        # compute which edge is cutted by the binning line along longitude
        # to select the  lon bin cutted edges with where is by far the fastest option
        # compared to using ...
        # idx_lonbin  = (  (data.edge_x[0,:]-lon_i)*(data.edge_x[1,:]-lon_i) <= 0.) & \
        #                  (abs(data.edge_x[0,:]-lon_i)<50.) & (abs(data.edge_x[1,:]-lon_i)<50. )
        # data_lonbin = data.groupby(idx_lonbin)[True]
        # --> groupby is here a factor 5-6 slower than using isel+np.where
        data_lonbin = data.isel(edg_n=np.where(  
                        ((data.edge_x[0,:]-lon_i)*(data.edge_x[1,:]-lon_i) <= 0.) & \
                        (abs(data.edge_x[0,:]-lon_i)<50.) & (abs(data.edge_x[1,:]-lon_i)<50. ))[0])
        
        # change direction of edge to make it consistent
        idx_direct = data_lonbin.edge_x[0,:]<=lon_i
        data_lonbin.edge_dx_lr[:,idx_direct] = -data_lonbin.edge_dx_lr[:,idx_direct]
        data_lonbin.edge_dy_lr[:,idx_direct] = -data_lonbin.edge_dy_lr[:,idx_direct]
        del(idx_direct)
        
        # compute transport u,v --> u*dx,v*dy
        # --> this when data_lonbin['edge_dx_lr'] &  data_lonbin['edge_dy_lr'] is cross-edge norm vector
        #data_lonbin['u'] = data_lonbin['u'] * data_lonbin['edge_dx_lr'] * inSv * (-1)
        #data_lonbin['v'] = data_lonbin['v'] * data_lonbin['edge_dy_lr'] * inSv * (-1)
        
        # --> this when data_lonbin['edge_dx_lr'] &  data_lonbin['edge_dy_lr'] is cross-edge vector
        data_lonbin['edge_dx_lr'][0,:] = -data_lonbin['edge_dx_lr'][0,:] 
        data_lonbin['edge_dy_lr'][1,:] = -data_lonbin['edge_dy_lr'][1,:] 
        data_lonbin['u'] = data_lonbin['u'] * data_lonbin['edge_dy_lr'] * inSv * (-1)
        data_lonbin['v'] = data_lonbin['v'] * data_lonbin['edge_dx_lr'] * inSv * (-1)
        
        # sum already over vflux contribution from left and right triangle 
        data_lonbin['u'] = data_lonbin['u'].sum(dim='n2', skipna=True) * data_lonbin['dz']
        data_lonbin['v'] = data_lonbin['v'].sum(dim='n2', skipna=True) * data_lonbin['dz']
        
        #_______________________________________________________________________
        # loop over latitudinal bins, here somehow using groupby_bins is faster 
        # than using a for loop with np.where(...)...
        # for iy, lat_i in enumerate(lat):
        #     data_latbin = data_lonbin.isel(edg_n=np.where( 
        data_latbin = data_lonbin.groupby_bins('edge_my',lat)
        del(data_lonbin)
        data_latbin = data_latbin.sum(skipna=True).sum(dim='nz1', skipna=True)
        return(data_latbin['u'] + data_latbin['v'])
    
    #___________________________________________________________________________
    # do serial loop over longitudinal bins
    if not do_parallel:
        ts = ts1 = clock.time()
        if do_info: print('\n ___loop over longitudinal bins___'+'_'*90, end='\n')
        for ix, lon_i in enumerate(hbstreamf.lon):
            #_______________________________________________________________________
            if do_info: print('{:+06.1f}|'.format(lon_i), end='')
            if np.mod(ix+1,15)==0 and do_info:
                print(' > time: {:2.1f} sec.'.format((clock.time()-ts1)), end='\n')
                ts1 = clock.time()
            hbstreamf['hbstreamf'][:,ix] = hbstrfbin_over_lon(lon_i, lat, data)
    
    # do parallel loop over longitudinal bins        
    else:
        ts = ts1 = clock.time()
        if do_info: print('\n ___parallel loop over longitudinal bins___'+'_'*1, end='\n')
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_workers)(delayed(hbstrfbin_over_lon)(lon_i, lat, data) for lon_i in hbstreamf.lon)
        hbstreamf['hbstreamf'][:,:] = xr.concat(results, dim='nlon').transpose()
        
    #___________________________________________________________________________
    hbstreamf['hbstreamf'] =-hbstreamf['hbstreamf'].cumsum(dim='nlat', skipna=True)#+150.0 
    #hbstreamf['hbstreamf'] = hbstreamf['hbstreamf'].transpose()
    hbstreamf['hbstreamf'].data = hbstreamf['hbstreamf'].data-hbstreamf['hbstreamf'].data[-1,:]
    
    # impose periodic boundary condition
    hbstreamf['hbstreamf'].data[:,-1] = hbstreamf['hbstreamf'].data[:,-2]
    hbstreamf['hbstreamf'].data[:, 0] = hbstreamf['hbstreamf'].data[:, 1]
    if do_info: print(' --> total elasped time: {:3.3f} min.'.format((clock.time()-ts)/60))      
    
    #___________________________________________________________________________
    return(hbstreamf)



#+___COMPUTE HORIZONTAL BAROTROPIC STREAM FUNCTION TROUGH BINNING______________+
#|                                                                             |
#+_____________________________________________________________________________+
# try to take full advantage of xarray and dask
def calc_hbarstreamf_fast_lessmem(mesh, data, mdiag, lon, lat, do_info=True, do_parallel=True, n_workers=10):
    
    #___________________________________________________________________________
    # Create xarray dataset for hor. bar. streamf
    vname, vname2 = 'u', 'v'
    
    # define variable attributes    
    data_attr              = data[vname].attrs
    data_attr['long_name' ]= 'Horizontal. Barotropic \n Streamfunction'
    data_attr['short_name']= 'Horiz. Barotr. Streamf.'
    data_attr['units'     ]= 'Sv'
    
    # define variable 
    data_vars              = dict()
    dims                   = ['nlat', 'nlon']
    dims_size              = [lat.size-1, lon.size-1]
    data_vars['hbstreamf'] = (dims, np.zeros(dims_size, dtype='float32'), data_attr) 
    
    # define coordinates
    lon, lat = lon.astype('float32'), lat.astype('float32')
    coords    = {'lon' : (['nlon' ], (lon[1:]+lon[:-1])/2 ), 
                 'lat' : (['nlat' ], (lat[1:]+lat[:-1])/2 ), }
    
    # create dataset
    hbstreamf = xr.Dataset(data_vars=data_vars, coords=coords, attrs=data.attrs)
    del(data_vars, coords, data_attr)
    
    #___________________________________________________________________________
    # factors for volume flux computation
    inSv = 1.0e-6
    
    #___________________________________________________________________________
    # define function for longitudinal binning --> should be possible to parallelize
    # this loop since each lon bin is independent
    def hbstrfbin_over_lon(lon_i, lat, data, mdiag):
        #_______________________________________________________________________
        # compute which edge is cutted by the binning line along longitude
        # to select the  lon bin cutted edges with where is by far the fastest option
        # compared to using ...
        # idx_lonbin  = (  (data.edge_x[0,:]-lon_i)*(data.edge_x[1,:]-lon_i) <= 0.) & \
        #                  (abs(data.edge_x[0,:]-lon_i)<50.) & (abs(data.edge_x[1,:]-lon_i)<50. )
        # data_lonbin = data.groupby(idx_lonbin)[True]
        # --> groupby is here a factor 5-6 slower than using isel+np.where
        #warnings.filterwarnings("ignore", category=UserWarning, message="Sending large graph of size")
        #warnings.filterwarnings("ignore", category=UserWarning, message="Large object of size \\d+\\.\\d+ detected in task graph")
        mdiag_lonbin = mdiag.isel(edg_n=np.where(  
                        ((mdiag.edge_x[0,:]-lon_i)*(mdiag.edge_x[1,:]-lon_i) <= 0.) & \
                        (abs(mdiag.edge_x[0,:]-lon_i)<50.) & (abs(mdiag.edge_x[1,:]-lon_i)<50. ))[0]).load()
        
        #data_lonbin = data.isel(elem=xr.DataArray(mdiag_lonbin.edge_tri, dims=['n2', 'edg_n'])) #, nz1=data.nzi.load())
        data_lonbin = data.isel(elem=mdiag_lonbin.edge_tri) #, nz1=data.nzi.load())
        data_lonbin = data_lonbin.assign_coords(edge_my=mdiag_lonbin.edge_my)
        #warnings.resetwarnings()
        
        # change direction of edge to make it consistent
        idx_direct = mdiag_lonbin.edge_x[0,:]<=lon_i
        mdiag_lonbin.edge_dx_lr[:,idx_direct] = -mdiag_lonbin.edge_dx_lr[:,idx_direct]
        mdiag_lonbin.edge_dy_lr[:,idx_direct] = -mdiag_lonbin.edge_dy_lr[:,idx_direct]
        del(idx_direct)
        
        # compute transport u,v --> u*dx,v*dy
        # --> this when mdiag_lonbin['edge_dx_lr'] &  mdiag_lonbin['edge_dy_lr'] is cross-edge norm vector
        #data_lonbin['u'] = data_lonbin['u'] * mdiag_lonbin['edge_dx_lr'] * inSv * (-1)
        #data_lonbin['v'] = data_lonbin['v'] * mdiag_lonbin['edge_dy_lr'] * inSv * (-1)
        
        # --> this when mdiag_lonbin['edge_dx_lr'] &  mdiag_lonbin['edge_dy_lr'] is cross-edge vector
        # transform unit --> norm vector
        mdiag_lonbin['edge_dx_lr'][0,:] = -mdiag_lonbin['edge_dx_lr'][0,:] 
        mdiag_lonbin['edge_dy_lr'][1,:] = -mdiag_lonbin['edge_dy_lr'][1,:] 
        data_lonbin['u'] = data_lonbin['u'] * mdiag_lonbin['edge_dy_lr'] * inSv * (-1)
        data_lonbin['v'] = data_lonbin['v'] * mdiag_lonbin['edge_dx_lr'] * inSv * (-1)
        del(mdiag_lonbin)
        
        # sum already over vflux contribution from left and right triangle 
        data_lonbin['u'] = data_lonbin['u'].sum(dim='n2', skipna=True) * data_lonbin['dz']
        data_lonbin['v'] = data_lonbin['v'].sum(dim='n2', skipna=True) * data_lonbin['dz']
        
        #_______________________________________________________________________
        # loop over latitudinal bins, here somehow using groupby_bins is faster 
        # than using a for loop with np.where(...)...
        # for iy, lat_i in enumerate(lat):
        #     data_latbin = data_lonbin.isel(edg_n=np.where( 
        data_latbin = data_lonbin.groupby_bins('edge_my',lat)
        del(data_lonbin)
        data_latbin = data_latbin.sum(skipna=True).sum(dim='nz1', skipna=True)
        return(data_latbin['u'] + data_latbin['v'])
    
    #___________________________________________________________________________
    # do serial loop over longitudinal bins
    if not do_parallel:
        ts = ts1 = clock.time()
        if do_info: print('\n ___loop over longitudinal bins___'+'_'*90, end='\n')
        for ix, lon_i in enumerate(hbstreamf.lon):
            if do_info: print('{:+06.1f}|'.format(lon_i), end='')
            if np.mod(ix+1,15)==0 and do_info:
                print(' > time: {:2.1f} sec.'.format((clock.time()-ts1)), end='\n')
                ts1 = clock.time()
            hbstreamf['hbstreamf'][:,ix] = hbstrfbin_over_lon(lon_i, lat, data, mdiag).data
            #hbstreamf['hbstreamf'][:,ix] = hbstrfbin_over_lon(lon_i, lat, data, mdiag)
    
    # do parallel loop over longitudinal bins        
    else:
        ts = ts1 = clock.time()
        if do_info: print('\n ___parallel loop over longitudinal bins___'+'_'*1, end='\n')
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_workers)(delayed(hbstrfbin_over_lon)(lon_i, lat, data, mdiag) for lon_i in hbstreamf.lon)
        #hbstreamf['hbstreamf'][:,:] = xr.concat(results, dim='nlon').transpose()
        hbstreamf['hbstreamf'][:,:] = np.column_stack(results)
        
    #___________________________________________________________________________
    hbstreamf['hbstreamf'] =-hbstreamf['hbstreamf'].cumsum(dim='nlat', skipna=True)#+150.0 
    hbstreamf['hbstreamf'].data = hbstreamf['hbstreamf'].data-hbstreamf['hbstreamf'].data[-1,:]
    
    # impose periodic boundary condition
    hbstreamf['hbstreamf'].data[:,-1] = hbstreamf['hbstreamf'].data[:,-2]
    hbstreamf['hbstreamf'].data[:, 0] = hbstreamf['hbstreamf'].data[:, 1]
    if do_info: print(' --> total elasped time: {:3.3f} min.'.format((clock.time()-ts)/60))      
    
    #___________________________________________________________________________
    return(hbstreamf)



#+___COMPUTE HORIZONTAL BAROTROPIC STREAM FUNCTION TROUGH BINNING______________+
#|                                                                             |
#+_____________________________________________________________________________+
# try to take full advantage of xarray and dask
def calc_hbarstreamf_dask(mesh, data_edge, 
                          do_parallel               , 
                          parallel_nprc             , 
                          do_lon        = 'edge_x'  , 
                          do_lat        = 'edge_y'  ,
                          dlon          = 1.0       , 
                          dlat          = 1.0       , 
                          do_onelem     = True      ,
                          do_info       = True      ,
                          client        = None      ,
                          do_persist    = True      ,):
    
    #___________________________________________________________________________
    dimn_h, dimn_v = 'edg_n', None
    vname_list = list(data_edge.data_vars)
    for vi in vname_list:
        if 'u' in vi: vnameu=vi
        if 'v' in vi: vnamev=vi
    
    # save global and local variable attributes
    gattr = data_edge.attrs
    if 'time' in data_edge.dims: gattr['proj'] = 'xy+time'
    else                       : gattr['proj'] = 'xy'
    vattr = data_edge[vnameu].attrs
    
    #_______________________________________________________________________
    # determine/adapt actual chunksize
    nchunk = 1
    if do_parallel and isinstance(data_edge[vnameu].data, da.Array)==True :
        nchunk = len(data_edge.chunks[dimn_h])
        print(' --> nchunk=', nchunk, end='')   
        
        # after all the time and depth operation after the loading there will 
        # be worker who have no chunk piece to work on  --> therfore we need
        # to rechunk make sure the workload is distributed between all 
        # availabel worker equally         
        if nchunk<parallel_nprc*0.75:
            print(f' --> rechunk: {nchunk}', end='')
            rechunk_dict = dict({dimn_h: np.ceil(data_edge.sizes[dimn_h]/(parallel_nprc)).astype('int'), 'n2':-1})
            if 'time' in data_edge.dims: rechunk_dict.update({'time':-1})
            data_edge    = data_edge.chunk(rechunk_dict)
            nchunk       = len(data_edge.chunks[dimn_h])
            print(f' -> {nchunk}', end='')    
            if 'time' not in data_edge.dims: print('')
    
    #_______________________________________________________________________
    # create zonal/meridional bins
    lon_min    = float(np.floor(data_edge[ do_lon ].min().compute()))
    lon_max    = float(np.ceil( data_edge[ do_lon ].max().compute()))
    lon_bins   = np.arange(lon_min, lon_max+dlon, dlon)
    lon        = (lon_bins[1:]+lon_bins[:-1])*0.5
    nlon       = len(lon)
    
    lat_min    = float(np.floor(data_edge[ do_lat ].min().compute()))
    lat_max    = float(np.ceil( data_edge[ do_lat ].max().compute()))
    lat_bins   = np.arange(lat_min, lat_max+dlat, dlat)
    lat        = (lat_bins[1:]+lat_bins[:-1])*0.5
    nlat       = len(lat)
    
    #_______________________________________________________________________
    if do_persist: data_edge = data_edge.persist()
    #display(data_edg_box)
    
    #_______________________________________________________________________
    # Determine ntime and drop_axis
    ntime        = data_edge.sizes['time'] if 'time' in data_edge.dims else 1
    drop_axis    = [0, 1] if 'time' in data_edge.dims else [0]
    chunk_slices = (slice(None), None, slice(None)) if 'time' in data_edge.dims else (slice(None), slice(None))
        
    # make sure that the input variables all have the same dimensionality by inserting 
    # dummy 1 dimension 
    #     n2        ntime nz    nedge  
    # (slice(None), None, None, slice(None)) = ...[:, None, None, :]
    #     n2        ntime nedge  
    # (slice(None), None, slice(None)) = ...[:, None, :]
    chnk_edx  = data_edge[do_lon      ].data[chunk_slices]
    chnk_edy  = data_edge[do_lat      ].data[chunk_slices]
    chnk_tri  = data_edge['edge_tri'  ].data[chunk_slices]
    chnk_dx   = data_edge['edge_dx_lr'].data[chunk_slices]
    chnk_dy   = data_edge['edge_dy_lr'].data[chunk_slices]
    chnk_u    = data_edge[vnameu].data
    chnk_v    = data_edge[vnamev].data
    
    if isinstance(chnk_u, da.Array):
        bin_hbstrmf = da.map_blocks(calc_hbarstreamf_chnk     ,
                                lon_bins, lat_bins         ,   # mean bin definitions
                                chnk_edx, chnk_edy         ,   # lon/lat edge coordinates
                                chnk_tri                   ,   
                                chnk_dx, chnk_dy           ,
                                chnk_u, chnk_v             ,   
                                do_onelem                  ,  
                                dtype     = np.float32     ,   # Tuple dtype
                                drop_axis = drop_axis      ,   # drop dim nz1
                                chunks    = (2*ntime*nlon*nlat, ) # Output shape
                                )
        #_______________________________________________________________________
        # reshape axis over chunks 
        if 'time' in data_edge.dims:
            bin_hbstrmf = bin_hbstrmf.reshape((nchunk, 2, ntime, nlat, nlon))
        else: 
            bin_hbstrmf = bin_hbstrmf.reshape((nchunk, 2, nlat, nlon))
            
        #_______________________________________________________________________
        # do dask axis reduction across chunks dimension
        bin_hbstrmf = da.reduction(bin_hbstrmf,                   
                                chunk     = lambda x, axis=None, keepdims=None: x,  # Updated to handle axis and keepdims
                                aggregate = np.sum,
                                dtype     = np.float32,
                                axis      = 0,
                                ).compute()# Create xarray dataset
        if client is not None: client.rebalance()
            
    else:
        bin_hbstrmf = calc_hbarstreamf_chnk(lon_bins, lat_bins  , 
                                        chnk_edx, chnk_edy  , 
                                        chnk_tri            ,   # area weight
                                        chnk_dx, chnk_dy    ,
                                        chnk_u, chnk_v      ,   # data chunk piece
                                        do_onelem)
        if 'time' in data_edge.dims:
            bin_hbstrmf = bin_hbstrmf.reshape((2, ntime, nlat, nlon))
        else: 
            bin_hbstrmf = bin_hbstrmf.reshape((2, nlat, nlon))
                
    #___________________________________________________________________________
    # convert zeros to nan values via counter
    lsmask = (bin_hbstrmf[1]==0)
    
    inSv = 1.0e-6
    bin_hbstrmf = bin_hbstrmf[0] * inSv 
    
    # do cumulativ sum along lat dimension
    bin_hbstrmf = bin_hbstrmf.cumsum(axis=-2)
    #bin_hbstrmf = -np.flip(np.cumsum(np.flip(bin_hbstrmf, axis=-2), axis=-2), axis=-2)
    
    if 'time' in data_edge.dims: 
        bin_hbstrmf = bin_hbstrmf-bin_hbstrmf[:, -1:, :]
        
        # impose periodic boundary condition
        bin_hbstrmf[:, :, -1] = bin_hbstrmf[:, :, -2]
        bin_hbstrmf[:, :,  0] = bin_hbstrmf[:, :,  1]
        bin_hbstrmf[:, :, -1] = bin_hbstrmf[:, :,  0] = (bin_hbstrmf[:, :, -1]+bin_hbstrmf[:, :, 0])*0.5
    else                       : 
        bin_hbstrmf = bin_hbstrmf-bin_hbstrmf[   -1, :] 
        
        # impose periodic boundary condition
        bin_hbstrmf[:, -1] = bin_hbstrmf[:, -2]
        bin_hbstrmf[:,  0] = bin_hbstrmf[:,  1]
        bin_hbstrmf[:, -1] = bin_hbstrmf[:,  0] = (bin_hbstrmf[:, -1]+bin_hbstrmf[:, 0])*0.5
    
    # put in land sea mask 
    bin_hbstrmf[lsmask==True] = np.nan
    
    #___________________________________________________________________________
    # define variable attributes    
    vattr['long_name' ]= 'Horizontal. Barotropic \n Streamfunction'
    vattr['short_name']= 'Horiz. Barotr. Streamf.'
    vattr['units'     ]= 'Sv'
    
    # define variable 
    data_vars, coords, dim_n, dim_s = dict(), dict(), list(), list()
    if 'time' in data_edge.dims: dim_n.append('time')
    dim_n.append('lat')
    dim_n.append('lon')
    for dim_ni in dim_n:
        if   dim_ni=='time': dim_s.append(data_edge.sizes['time']); coords['time' ]=(['time'], data_edge['time'].data) 
        elif dim_ni=='lat' : dim_s.append(lat_bins.size          ); coords['lat'  ]=(['lat' ], lat) 
        elif dim_ni=='lon' : dim_s.append(lon_bins.size          ); coords['lon'  ]=(['lon' ], lon) 
    data_vars['hbstreamf'] = (dim_n, bin_hbstrmf, vattr)     
    hbstreamf = xr.Dataset(data_vars=data_vars, coords=coords, attrs=gattr)
    del(data_vars, coords)
    
    #___________________________________________________________________________
    return(hbstreamf)



def calc_hbarstreamf_chnk(lon_bins, lat_bins  , 
                          chnk_edx, chnk_edy  , 
                          chnk_tri            , 
                          chnk_dx, chnk_dy    ,
                          chnk_u, chnk_v      ,   # data chunk piece
                          do_onelem):
    
    #___________________________________________________________________________
    if   np.ndim(chnk_u) == 3: 
        chnk_edx = chnk_edx[:, 0, :]
        chnk_edy = chnk_edy[:, 0, :]
        chnk_tri = chnk_tri[:, 0, :]
        n2, ntime, ned = chnk_u.shape
        # expand everything to 4d (n2, ntime, nz1, edg_n) but now ntime=1
        #                n2          ntime        nz    nedge 
        #               [:         , :          , None, :          ]
        chunk_slices = (slice(None), slice(None), slice(None))
        
    elif np.ndim(chnk_u) == 2: 
        ntime     = 1
        # expand everything to 4d (n2, ntime, nz1, edg_n) but now ntime=1
        #                n2          ntime nz    nedge 
        #               [:         , None, None, :          ]
        chunk_slices = (slice(None), None, slice(None))
    
    # make everything 4d by creater dummy dimension of size=1    
    chnk_dx   = chnk_dx[chunk_slices]
    chnk_dy   = chnk_dy[chunk_slices]
    chnk_u    = chnk_u[ chunk_slices]
    chnk_v    = chnk_v[ chunk_slices]
    
    #___________________________________________________________________________
    # only needthe additional dimension at the point where the function is started
    lon           = (lon_bins[1:] + lon_bins[:-1])*0.5
    binned_hstrmf = np.zeros((2, ntime, len(lat_bins)-1, len(lon_bins)-1), dtype=np.float32)
    
    #___________________________________________________________________________
    # compute which edge is cutted by the longitudinal binning line. We do this 
    # here without a binning approach since we need to know how to flip the direction 
    # of the edge_dxdy vector --> otherwise the computation wont work
    # --> idx_direct = chnk_edx[0, idx_cut[idx_valid]]<=lon[ii]
    #     chnk_dx_cut[:, :, idx_direct] = -chnk_dx_cut[:, :, idx_direct]
    #     chnk_dy_cut[:, :, idx_direct] = -chnk_dy_cut[:, :, idx_direct]
    #     del(idx_direct)
    # also here kick out the periodic boundary edges 
    for ii, lon_i in enumerate(lon):
        idx_cut = np.where( ((chnk_edx[0, :]-lon_i)*(chnk_edx[1, :]-lon_i) <= 0.0) &  
                             (abs(chnk_edx[0,:]-chnk_edx[1,:]) < 180.0) )[0]
                             #(abs(chnk_edx[0,:]-lon_i)<50.) & (abs(chnk_edx[1,:]-lon_i)<50. ))[0]
        if len(idx_cut)==0: continue
    
        # now do binning approach in latitudinal direction, compute which edges are 
        # within latitudinal bin 
        lat_indices = np.digitize(chnk_edy[ :, idx_cut].sum(axis=0)*0.5, lat_bins) - 1
        idx_valid   = ((lat_indices >= 0) & (lat_indices < len(lat_bins)-1))
        
        # reduce edges to the onees that are only cutted by the longitudinal 
        # binning line
        chnk_dx_cut = chnk_dx[ :, :, idx_cut[idx_valid]]
        chnk_dy_cut = chnk_dy[ :, :, idx_cut[idx_valid]]
        chnk_u_cut  = chnk_u[  :, :, idx_cut[idx_valid]]
        chnk_v_cut  = chnk_v[  :, :, idx_cut[idx_valid]]
        
        # transform cross-edge vector --> norm vector
        chnk_dx_cut[0,:] = -chnk_dx_cut[0, :] 
        chnk_dy_cut[1,:] = -chnk_dy_cut[1, :]
        
        # flip norm vector dependent on edge orientation with respect to the 
        # longitudinal binning line 
        idx_direct = chnk_edx[0, idx_cut[idx_valid]]<=lon[ii]
        chnk_dx_cut[:, :, idx_direct] = -chnk_dx_cut[:, :, idx_direct]
        chnk_dy_cut[:, :, idx_direct] = -chnk_dy_cut[:, :, idx_direct]
        del(idx_direct)
        
        
        if do_onelem:
            # make sure that value of right boundary triangle is zero when boundary edge 
            # --> if velocities, or tu, tv are defined on elements
            chnk_u_cut[1, :, chnk_tri[1, idx_cut[idx_valid]]<0] = 0.0
            chnk_v_cut[1, :, chnk_tri[1, idx_cut[idx_valid]]<0] = 0.0
            
            # compute transport 
            for ed_i in range(chnk_u_cut.shape[2]):
                jj = lat_indices[ed_i]
                aux_u_cut = (chnk_u_cut[:,:,ed_i]*chnk_dy_cut[:,:,ed_i]) + (chnk_v_cut[:,:,ed_i]*chnk_dx_cut[:,:,ed_i]) 
                binned_hstrmf[0,:, jj, ii] = binned_hstrmf[0,:, jj, ii] + np.nansum(aux_u_cut, axis=(0,))
                binned_hstrmf[1,:, jj, ii] = binned_hstrmf[1,:, jj, ii] + 1
            del(aux_u_cut)
            
        else:
            # compute transport 
            for ed_i in range(chnk_u_cut.shape[2]):
                jj = lat_indices[ed_i]
                aux_u_cut = ((chnk_u_cut[0, :, ed_i]+chnk_u_cut[1, :, ed_i])*0.5*chnk_dy_cut[:,:,ed_i] + 
                             (chnk_v_cut[0, :, ed_i]+chnk_v_cut[1, :, ed_i])*0.5*chnk_dx_cut[:,:,ed_i])
                binned_hstrmf[0,:, jj, ii] = binned_hstrmf[0,:, jj, ii] + np.nansum(aux_u_cut, axis=(0,))
                binned_hstrmf[1,:, jj, ii] = binned_hstrmf[1,:, jj, ii] + 1
            del(aux_u_cut)
        
        del(chnk_dx_cut, chnk_dy_cut, chnk_u_cut, chnk_v_cut, idx_valid, lat_indices)
        
    return(binned_hstrmf.flatten())



#+___COMPUTE HORIZONTAL BAROTROPIC STREAMFUNCTION BY P1 FE LEAST SQUARES_______+
#|                                                                             |
#+_____________________________________________________________________________+
# Theory and method (calc_hbarstreamf_fem, _calc_hbarstreamf_fem_system)
#
# 1) Problem: the vertically integrated transport (U, V) [m^2/s] is, up to a
#    small divergent part, non-divergent, so it can be written by a
#    streamfunction psi [m^3/s]:
#
#        U = -dpsi/dy ,  V = dpsi/dx   <=>   grad(psi) = (V, -U) = k x (U, V)
#
#    The binning method (calc_hbarstreamf_dask) integrates U along meridians
#    (cumsum in latitude) on a regular grid. Here psi is computed directly on
#    the FESOM2 nodes instead.
#
# 2) Least squares: psi is approximated by continuous piecewise linear (P1)
#    finite elements, psi_h = sum_i psi_i phi_i(x), phi_i = hat function of
#    node i. grad(psi_h) is constant per element, (U, V) is constant per
#    element (FESOM2 velocity lives on elements), so the misfit is minimised
#    element by element with area weights:
#
#        J(psi) = sum_e A_e | grad(psi_h)_e - (V_e, -U_e) |^2  --> min
#
#    dJ/dpsi_i = 0 gives the normal equations (the P1 stiffness matrix, i.e.
#    the discrete Laplacian, and a weak-form "curl" of (U, V) as RHS):
#
#        K psi = b ,  K_ij = sum_e A_e grad(phi_i)_e . grad(phi_j)_e
#                     b_i  = sum_e A_e grad(phi_i)_e . (V_e, -U_e)
#
#    This is the weak form of  laplace(psi) = curl_z(U, V)  with the natural
#    boundary condition  dpsi/dn = (V, -U).n = tangential transport  on every
#    boundary. Consequences:
#    - coasts, islands and the open cut of a regional domain need no extra
#      condition, no island circulation integrals are needed. Along a coast
#      with no normal flow psi comes out (nearly) constant by itself.
#    - Helmholtz decomposition: (U, V) = k x grad(psi) + grad(chi). The
#      divergent part grad(chi) (SSH tendency, time mean of a varying volume,
#      zstar) is orthogonal to the fitted space and is discarded; for chi = 0
#      on the coast its contribution to b vanishes exactly (verified with a
#      synthetic field: |psi| < 3e-5 Sv).
#    - an exactly rotational P1 field is recovered exactly (round-off).
#    - K is symmetric positive semi-definite, its null space is the constant
#      per connected piece of the domain: psi is fixed to 0 at one reference
#      node per piece (row/column removed), then K is SPD.
#
# 3) Geometry on the sphere: nodes are mapped to 3D Cartesian coordinates
#        P = R (cos(lat) cos(lon), cos(lat) sin(lon), sin(lat))
#    and every element is treated as a flat triangle p0, p1, p2 in 3D:
#        N = (p1-p0) x (p2-p0),  A = |N|/2,  n = N/|N|
#        grad(phi_0) = n x (p2-p1)/2A,  grad(phi_1) = n x (p0-p2)/2A,
#        grad(phi_2) = n x (p1-p0)/2A
#    (gradient of the barycentric coordinate = in-plane normal of the opposite
#    edge divided by the height). No lon/lat metric terms, no periodic
#    boundary and no pole singularity appear, so the augmented arrays
#    (mesh.e_ia, mesh.n_xa, ...) are not needed. (U, V) is turned into a 3D
#    vector with the local unit vectors at the element centroid:
#        e_E = (-sin(lon), cos(lon), 0)
#        e_N = (-sin(lat) cos(lon), -sin(lat) sin(lon), cos(lat))
#        (V, -U) --> V e_E - U e_N
#    The small angle between n and the radial direction at the centroid gives
#    a relative error O((h/R)^2) (< 1e-6 in the synthetic CORE2 test).
#
# 4) Numerics: K depends only on mesh, domain and reference node, so it is
#    factorised once (sparse LU, scipy.sparse.linalg.splu) and cached; each
#    data set or time step is then only an assembly of b (O(nelem)) plus a
#    forward/backward substitution; time steps are solved in blocks as a 2D
#    RHS (a long time series is loaded block by block, see nt_block). For
#    very large meshes solver='cg' (Jacobi preconditioned CG) avoids the
#    fill-in memory of the LU. The problem is elliptic, i.e. globally
#    coupled: the solve cannot be split into independent horizontal chunks.
#
# cache of the assembled and factorised system: the matrix depends only on the
# mesh, the domain and the reference node, not on the data
_hbarstreamf_fem_cache = dict()

def calc_hbarstreamf_fem(mesh, data,
                         box        = None          ,
                         ref_lonlat = [0.0, 90.0]   ,
                         ref_coast  = False         ,
                         solver     = 'splu'        ,
                         cg_rtol    = 1.0e-10       ,
                         nt_block   = 'auto'        ,
                         block_mem  = 0.5           ,
                         do_cache   = True          ,
                         do_info    = True          ,):
    """
    --> compute the horizontal barotropic streamfunction psi [Sv] on the native
        mesh nodes by a least-squares fit of P1 finite elements (alternative to
        the binning approach of calc_hbarstreamf_dask, the regular lon/lat
        output of that function is not changed)::

            J(psi) = sum_e A_e | grad(psi)_e - (V_e, -U_e) |^2  --> min

            K psi = b,  K_ij = sum_e A_e grad(phi_i)_e . grad(phi_j)_e
                        b_i  = sum_e A_e grad(phi_i)_e . (V_e, -U_e)

        sign convention: U = -dpsi/dy, V = dpsi/dx, i.e. an anticyclonic NH gyre
        is a maximum and the eastward ACC gives psi(Antarctica) > psi(north),
        the same sign as calc_hbarstreamf_dask.

        - natural (Neumann) boundary conditions: coasts, islands and the cut at
          the edge of a regional domain need no special treatment, islands get
          their psi value from the fit. The divergent part of (U, V) (SSH
          tendency, time mean, zstar) is discarded.
        - the system is assembled on the sphere in 3D Cartesian coordinates
          (radius R_earth of sub_mesh.py), no periodic boundary or pole
          treatment is needed. (U, V) is expressed with the local east/north
          unit vectors at the element centroid. The element area is the 3D
          (flat triangle) area, not mesh.e_area.
        - the free constant is removed by psi = 0 at the reference node: the
          domain node nearest to ref_lonlat (optional: nearest coastal node).
          The default ref_lonlat=[0, 90] corresponds to calc_hbarstreamf_dask,
          which sets psi = 0 in the northernmost latitude bin. If the domain
          falls apart into disconnected pieces, every further piece gets psi=0
          at its node nearest to ref_lonlat (a warning is printed).
        - the factorisation (scipy.sparse.linalg.splu) is cached for a given
          mesh, domain and reference node; time steps are solved in blocks (nt_block).

    Parameters:

        :mesh:          fesom2 mesh object, node coordinates mesh.n_x, mesh.n_y
                        must be geographic (load_mesh_fesom2(..., do_rot='None')
                        for a mesh stored in geographic coordinates, which is
                        the standard nod2d.out)

        :data:          xarray dataset with the vertically integrated velocity
                        [m^2/s] on elements in GEOGRAPHIC components, the first
                        two data variables are taken as (U, V), e.g. from
                        load_data_fesom2(mesh, path, vname='vec+u+v',
                        do_zarithm='wint', do_ie2n=False, do_rot=...). Note:
                        do_zarithm='wint' is sum_k u_k*dz_k with the NOMINAL
                        layer thickness dz_k = |zlev[k]-zlev[k+1]| (no zstar
                        thickness change, no partial cells); below the bottom
                        FESOM writes _FillValue, read as NaN and skipped by
                        the sum (skipna=True). For output that is already rotated
                        back to geographic coordinates (global attribute
                        FESOM_autorotate_back_to_geo=1) load with do_rot=False,
                        otherwise with do_rot=True. Optional dimension 'time'
                        is kept. The input may be dask chunked in any way: it
                        is computed time block by time block (see nt_block),
                        each block as a whole horizontal field.

        :box:           None, 'global', [lonmin, lonmax, latmin, latmax] or
                        any other region accepted by do_boxmask (polygon,
                        shapefile). Elements whose centroid lies outside are
                        dropped, natural BC at the cut. (default=None, all
                        elements)

        :ref_lonlat:    list, [lon, lat] of the reference point psi=0,
                        mapped to the nearest domain node (default=[0, 90])

        :ref_coast:     bool, map ref_lonlat to the nearest coastal node of the
                        domain (node on a mesh boundary edge), so psi = 0 on
                        that coast (default=False)

        :solver:        str, 'splu' (direct, default) or 'cg' (conjugate
                        gradient with Jacobi preconditioner, for very large
                        meshes when splu needs too much memory)

        :cg_rtol:       float, relative residual tolerance for solver='cg'
                        (default=1e-10)

        :nt_block:      int, 'auto' or None, number of time steps loaded and
                        solved together; 'auto'/None derives it from block_mem.
                        The result does not depend on it (default='auto')

        :block_mem:     float, memory target [GB] of the float64 work arrays per
                        time block for nt_block='auto' (default=0.5). Note: the
                        float32 output (ntime x n2dn) is always held in memory

        :do_cache:      bool, keep/reuse the factorised system (default=True)

        :do_info:       bool, print info (default=True)

    Returns:

        :hbstreamf:     xarray dataset with variable 'hbstreamf' [Sv] on
                        'nod2' (plus 'time' if present), NaN outside the
                        domain, variable attributes as calc_hbarstreamf_dask

    ____________________________________________________________________________
    """
    import scipy.sparse        as sp
    import scipy.sparse.linalg as spl
    ts = time.time()

    #___________________________________________________________________________
    vname_list = list(data.data_vars)
    vnameu, vnamev = vname_list[0], vname_list[1]
    if 'elem' not in data[vnameu].dims:
        raise ValueError(' --> calc_hbarstreamf_fem: (U, V) must be on elements (load with do_ie2n=False)')
    if 'nz1' in data[vnameu].dims or 'nz' in data[vnameu].dims:
        raise ValueError(' --> calc_hbarstreamf_fem: (U, V) must be vertically integrated (do_zarithm=\'wint\')')

    # save global and local variable attributes
    gattr = data.attrs.copy()
    vattr = data[vnameu].attrs.copy()
    do_time = 'time' in data[vnameu].dims

    #___________________________________________________________________________
    # element/domain geometry and factorised system (cached)
    sysm = _calc_hbarstreamf_fem_system(mesh, box, ref_lonlat, ref_coast, solver, do_cache, do_info)

    #___________________________________________________________________________
    # time blocks: (U, V) is loaded, assembled and solved block by block, so a
    # long time series never has to be in memory as a whole (only the float32
    # output psi). The block size follows a memory target per block for the
    # float64 work arrays U, V (domain elements) and rhs, x (domain nodes):
    #
    #   time : [ block 0 ][ block 1 ] ... [ block n ]
    #             |  .isel(time=block).values  --> dask computes this block
    #             |  rhs = assemble(U, V)       --> numpy, O(nelem)
    #             |  x   = LU.solve(rhs)        --> cached factorisation
    #             v  psi[block, nodes] = x
    #
    # The columns of the RHS are solved independently, so the result does not
    # depend on the block size.
    ntime = data.sizes['time'] if do_time else 1
    nnod, nelm = sysm['nodes'].size, int(sysm['EM'].sum())
    if nt_block is None or nt_block == 'auto':
        nt_block = int(max(1, (block_mem*1024**3) // (8*(2*nelm + 2*nnod))))
    nt_block = int(min(max(1, nt_block), ntime))
    nblock   = int(np.ceil(ntime/nt_block))
    if do_info and nblock > 1: print(f' --> solve {ntime} time steps in {nblock} blocks of <= {nt_block}')

    inSv = 1.0e-6
    psi  = np.full((ntime, mesh.n2dn), np.nan, dtype=np.float32)
    keep = sysm['keep']
    res_all, nnan = np.zeros(ntime), 0
    for bi in range(nblock):
        t0, t1 = bi*nt_block, min((bi+1)*nt_block, ntime)

        #_______________________________________________________________________
        # load (U, V) of this block into memory: elem as last dimension -->
        # (nt, nelem). .values triggers the (dask parallel) loading, time mean
        # and vertical integration of the input for this block only; the FE
        # part below is plain numpy, since the elliptic solve couples all nodes
        # globally and cannot work chunk by chunk in the horizontal
        if do_time: dsel = data[[vnameu, vnamev]].isel(time=slice(t0, t1))
        else      : dsel = data[[vnameu, vnamev]]
        U = np.asarray(dsel[vnameu].transpose(..., 'elem').values, dtype=np.float64)
        V = np.asarray(dsel[vnamev].transpose(..., 'elem').values, dtype=np.float64)
        del(dsel)
        if not do_time: U, V = U[None, :], V[None, :]
        U, V = U[:, sysm['EM']], V[:, sysm['EM']]
        nnan_b = np.count_nonzero(~np.isfinite(U) | ~np.isfinite(V))
        if nnan_b > 0:
            # depth integrated velocity should be finite on all ocean elements
            nnan += nnan_b
            U, V = np.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0), np.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0)

        #_______________________________________________________________________
        # right-hand side b_i = sum_e A_e grad(phi_i).(V e_E - U e_N), gE/gN
        # contain A_e*grad(phi_a).e_E and A_e*grad(phi_a).e_N per element vertex
        # a, so b needs no 3D vector algebra per data set: every element adds
        # A_e*(V_e*grad(phi_a).e_E - U_e*grad(phi_a).e_N) to its three nodes
        # (np.add.at: unbuffered scatter-add, nodes are shared by elements)
        nt  = t1 - t0
        rhs = np.zeros((nnod, nt))
        for a in range(3):
            np.add.at(rhs, sysm['tl'][:, a], (V*sysm['gE'][a][None, :] - U*sysm['gN'][a][None, :]).T)
        del(U, V)

        #_______________________________________________________________________
        # solve K_r psi_r = b_r for all time steps of the block (columns of
        # rhs); K_r is K without the rows/columns of the pinned reference
        # node(s), which keep psi = 0. The pinned rows of b are dropped: they
        # carry the flux balance of the reference node, which is fulfilled by
        # the remaining equations up to the divergent part of (U, V)
        x = np.zeros((nnod, nt))
        if sysm['LU'] is not None:
            x[keep, :] = sysm['LU'].solve(np.ascontiguousarray(rhs[keep, :]))
        else:
            Kr, Mi = sysm['Kr'], sysm['Mi']
            for ti in range(nt):
                try   : xi, info = spl.cg(Kr, rhs[keep, ti], rtol=cg_rtol, atol=0.0, M=Mi, maxiter=20000)
                except TypeError: # scipy < 1.12
                        xi, info = spl.cg(Kr, rhs[keep, ti], tol =cg_rtol, atol=0.0, M=Mi, maxiter=20000)
                if info != 0: print(f' --> warning: cg not converged at time {t0+ti}, info={info}')
                x[keep, ti] = xi
        # relative residual of the full system incl. pinned rows (the pinned
        # rows show how far (U, V) is from divergence free at the pin)
        res_all[t0:t1] = np.linalg.norm(sysm['K']@x - rhs, axis=0)/np.maximum(np.linalg.norm(rhs, axis=0), 1e-300)

        #_______________________________________________________________________
        # psi on all nodes [Sv], NaN outside the domain
        psi[t0:t1, sysm['nodes']] = (x*inSv).T
        del(rhs, x)

    if nnan > 0: print(f' --> warning: {nnan} non-finite (U, V) values in the domain set to 0')
    if do_info:
        print(' --> rel. residual |K psi - b|/|b| (incl. pinned rows): {:s}'.format(
              ' '.join(f'{r:.1e}' for r in res_all[:min(ntime, 6)]) + (' ...' if ntime > 6 else '')
              + (f', max {res_all.max():.1e}' if ntime > 6 else '')))
    if not do_time: psi = psi[0, :]

    #___________________________________________________________________________
    # define variable attributes, same as calc_hbarstreamf_dask
    vattr['long_name' ]= 'Horizontal. Barotropic \n Streamfunction'
    vattr['short_name']= 'Horiz. Barotr. Streamf.'
    vattr['units'     ]= 'Sv'
    vattr['method'    ]= 'P1 FE least squares, psi=0 at lon={:.2f}, lat={:.2f}'.format(*sysm['ref_lonlat'])

    data_vars, coords = dict(), dict()
    dim_n = ['time', 'nod2'] if do_time else ['nod2']
    if do_time: coords['time'] = (['time'], data['time'].data)
    coords['lon'] = (['nod2'], mesh.n_x.astype('float32'))
    coords['lat'] = (['nod2'], mesh.n_y.astype('float32'))
    data_vars['hbstreamf'] = (dim_n, psi, vattr)
    hbstreamf = xr.Dataset(data_vars=data_vars, coords=coords, attrs=gattr)
    del(data_vars, coords)
    if do_info: print(' --> total elasped time: {:3.3f} min.'.format((time.time()-ts)/60))

    #___________________________________________________________________________
    return(hbstreamf)



#
#
#_______________________________________________________________________________
def _calc_hbarstreamf_fem_system(mesh, box, ref_lonlat, ref_coast, solver, do_cache, do_info):
    """
    --> assemble (and cache) the P1 least-squares system of calc_hbarstreamf_fem
        on the sphere in 3D Cartesian coordinates::

            P = R (cos(lat) cos(lon), cos(lat) sin(lon), sin(lat))
            N = (p1-p0) x (p2-p0), 2A = |N|, n = N/|N|
            grad(phi_0) = n x (p2-p1)/2A,  grad(phi_1) = n x (p0-p2)/2A,
            grad(phi_2) = n x (p1-p0)/2A

    Returns:

        :sysm:  dict with domain element mask EM, domain nodes, local element
                connectivity tl, A*grad(phi).e_E (gE) and A*grad(phi).e_N (gN),
                full matrix K, keep mask (not pinned), LU factorisation (or
                Kr and Jacobi preconditioner Mi for solver='cg'), ref_lonlat
                of the chosen reference node
    ____________________________________________________________________________
    """
    import hashlib
    import scipy.sparse        as sp
    import scipy.sparse.linalg as spl
    from scipy.sparse.csgraph import connected_components
    from .sub_mesh import R_earth
    ts = time.time()

    #___________________________________________________________________________
    # 3D node positions (sphere of radius R_earth, the FESOM2 value, psi scales
    # linearly with R) and element centroid lon/lat from the 3D mean (no
    # cyclic-boundary issue at the dateline, unlike lon/lat averaging)
    e_i = np.asarray(mesh.e_i, dtype=np.int64)
    la, lo = np.deg2rad(np.asarray(mesh.n_y, dtype=np.float64)), np.deg2rad(np.asarray(mesh.n_x, dtype=np.float64))
    Pc  = R_earth*np.c_[np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)]
    rc  = Pc[e_i[:, 0]] + Pc[e_i[:, 1]] + Pc[e_i[:, 2]]
    rc /= np.linalg.norm(rc, axis=1)[:, None]
    clo, cla = np.arctan2(rc[:, 1], rc[:, 0]), np.arcsin(np.clip(rc[:, 2], -1.0, 1.0))
    del(rc)

    #___________________________________________________________________________
    # domain element mask
    if box is None or (isinstance(box, str) and box == 'global'):
        EM = np.ones(mesh.n2de, dtype=bool)
    else:
        EM = np.asarray(do_boxmask(mesh, box, do_elem=True, mesh_x=np.rad2deg(clo), mesh_y=np.rad2deg(cla)), dtype=bool)
    if not EM.any(): raise ValueError(' --> calc_hbarstreamf_fem: no elements in the domain box')

    #___________________________________________________________________________
    # check cache
    key = (str(getattr(mesh, 'path', '')), mesh.n2dn, mesh.n2de, hashlib.sha1(EM.tobytes()).hexdigest(),
           hashlib.sha1(e_i.tobytes()).hexdigest()[:16], tuple(np.round(np.asarray(ref_lonlat, dtype=float), 6)),
           bool(ref_coast), solver)
    if do_cache and key in _hbarstreamf_fem_cache:
        if do_info: print(' --> use cached FE least-squares system')
        return(_hbarstreamf_fem_cache[key])

    #___________________________________________________________________________
    # domain nodes and local connectivity
    te    = e_i[EM]
    nodes = np.unique(te)
    loc   = -np.ones(mesh.n2dn, dtype=np.int64)
    loc[nodes] = np.arange(nodes.size)
    tl    = loc[te]

    #___________________________________________________________________________
    # element geometry: 3D area and gradients of the barycentric basis
    # (flat triangle in 3D, see theory block above). n x edge rotates the
    # edge by 90 deg in the element plane, dividing by 2A gives the inward
    # normal of the opposite edge over the triangle height = grad(phi)
    p0, p1, p2 = Pc[te[:, 0]], Pc[te[:, 1]], Pc[te[:, 2]]
    Nv  = np.cross(p1-p0, p2-p0)
    A2  = np.linalg.norm(Nv, axis=1)
    Nh  = Nv/A2[:, None]
    Ae  = 0.5*A2
    G   = [np.cross(Nh, ed)/A2[:, None] for ed in (p2-p1, p0-p2, p1-p0)]
    del(Nv, Nh, p0, p1, p2)

    # local east/north unit vectors at the element centroid
    ceo, cea = clo[EM], cla[EM]
    EEc = np.c_[-np.sin(ceo), np.cos(ceo), np.zeros(ceo.size)]
    ENc = np.c_[-np.sin(cea)*np.cos(ceo), -np.sin(cea)*np.sin(ceo), np.cos(cea)]
    gE  = [Ae*np.einsum('ij,ij->i', G[a], EEc) for a in range(3)]
    gN  = [Ae*np.einsum('ij,ij->i', G[a], ENc) for a in range(3)]

    #___________________________________________________________________________
    # stiffness matrix K_ij = sum_e A_e grad(phi_i).grad(phi_j): 3x3 element
    # matrices scattered into a sparse matrix, csr_matrix sums the duplicate
    # (row, col) entries of elements sharing a node pair
    rows, cols, vals = list(), list(), list()
    for a in range(3):
        for b in range(3):
            rows.append(tl[:, a]); cols.append(tl[:, b]); vals.append(Ae*np.einsum('ij,ij->i', G[a], G[b]))
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nodes.size, nodes.size))
    del(rows, cols, vals, G, EEc, ENc)

    #___________________________________________________________________________
    # reference node: nearest (chord distance) domain node to ref_lonlat,
    # optionally restricted to coastal nodes (nodes of mesh boundary edges)
    rla, rlo = np.deg2rad(ref_lonlat[1]), np.deg2rad(ref_lonlat[0])
    pref     = R_earth*np.array([np.cos(rla)*np.cos(rlo), np.cos(rla)*np.sin(rlo), np.sin(rla)])
    dist     = np.linalg.norm(Pc[nodes]-pref[None, :], axis=1)
    if ref_coast:
        ed  = np.sort(np.vstack([e_i[:, [0, 1]], e_i[:, [1, 2]], e_i[:, [2, 0]]]), axis=1)
        edk, cnt = np.unique(ed[:, 0]*mesh.n2dn + ed[:, 1], return_counts=True)
        ecst = edk[cnt == 1]
        iscoast = np.zeros(mesh.n2dn, dtype=bool)
        iscoast[ecst//mesh.n2dn] = True
        iscoast[ecst %mesh.n2dn] = True
        del(ed, edk, cnt, ecst)
        if iscoast[nodes].any(): dist = np.where(iscoast[nodes], dist, np.inf)
        else                   : print(' --> warning: no coastal node in the domain, use nearest node as reference')
    iref = int(np.argmin(dist))

    #___________________________________________________________________________
    # K is singular by one constant per connected piece (natural BC everywhere).
    # A box cut can isolate small pieces (e.g. north of 60N on CORE2: Baltic,
    # bays in Alaska and Okhotsk, 7 pieces). Without own pin these would stay
    # singular, so: pin one node per connected piece (the piece of the reference
    # node at iref, every other piece at its node nearest to ref_lonlat)
    ncomp, lab = connected_components(K, directed=False)
    pin = [iref]
    if ncomp > 1:
        dist_all = np.linalg.norm(Pc[nodes]-pref[None, :], axis=1)
        for ci in range(ncomp):
            if ci == lab[iref]: continue
            idx = np.where(lab == ci)[0]
            pin.append(int(idx[np.argmin(dist_all[idx])]))
        print(f' --> warning: domain consists of {ncomp} disconnected pieces, psi=0 is set separately in each piece')
    keep = np.ones(nodes.size, dtype=bool)
    keep[pin] = False

    #___________________________________________________________________________
    # factorise the reduced system
    Kr = K[keep][:, keep].tocsc()
    LU, Mi = None, None
    if solver == 'splu':
        LU = spl.splu(Kr)
        Kr = None
    elif solver == 'cg':
        Kr = Kr.tocsr()
        Mi = sp.diags(1.0/Kr.diagonal())
    else:
        raise ValueError(f' --> calc_hbarstreamf_fem: solver={solver} not supported, use splu or cg')

    sysm = dict({'EM':EM, 'nodes':nodes, 'tl':tl, 'gE':gE, 'gN':gN, 'K':K, 'keep':keep, 'LU':LU, 'Kr':Kr, 'Mi':Mi,
                 'ref_lonlat':(float(mesh.n_x[nodes[iref]]), float(mesh.n_y[nodes[iref]])), 'ncomp':ncomp,
                 'Ae':Ae})
    if do_info:
        print(' --> FE least-squares system: {:d} elem, {:d} nodes, {:d} piece(s), ref. node {:d} at lon={:.2f}, lat={:.2f}, {:.1f} s'.format(
              int(EM.sum()), nodes.size, ncomp, int(nodes[iref]), *sysm['ref_lonlat'], time.time()-ts))
    if do_cache: _hbarstreamf_fem_cache[key] = sysm
    return(sysm)
