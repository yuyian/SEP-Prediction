rm(list=ls())
####----------------------------------------------------------------------------
#  load in the original raw data
####----------------------------------------------------------------------------
df_sharp=read.csv("/data_unprocessed/unprocessedclean_SHARP_20100501_20240224.csv",check.names = FALSE)
csv_files=list.files(path = paste0('data_unprocessed/sharp_uncombined/'), pattern = "\\.csv$", full.names = TRUE)
combined_data=do.call(rbind, lapply(csv_files, read.csv))
time_vec_clean=gsub("_", " ", sub("_TAI$", "", combined_data$T_REC))
time_vec_posix=as.POSIXct(time_vec_clean, format="%Y.%m.%d %H:%M:%S",tz="UTC")
time_vec_formatted=as.POSIXct(format(time_vec_posix, "%Y/%m/%d %H:%M:%S"),format="%Y/%m/%d %H:%M:%S",tz="UTC")
combined_data$sharp_time=time_vec_formatted
df_sharp2=combined_data[order(combined_data$sharp_time), ]
df_flare=read.csv("/data_unprocessed/GoesFlareList-75-24.csv",check.names = FALSE)
df_flare2=read.csv('/data_unprocessed/sunpy_go16_240201_250930.csv',check.names = FALSE)
df_CME=read.csv("/data_unprocessed/CME_list_merged.csv",check.names = FALSE)
df_SEP=read.csv("/data_unprocessed/GOES_integral_PRIMARY.1986-02-03.2025-09-10_sep_events.csv",check.names = FALSE)
# df_SEP file is provided by the FetchSEP (Whitman, 2025) python module
####----------------------------------------------------------------------------
#  Data preparation
####----------------------------------------------------------------------------
library(lubridate)
convert_datetime=function(date_str) {
  date_parsed =as.POSIXct(date_str, format="%Y/%m/%d %H:%M:%S",tz="UTC")
  if (is.na(date_parsed)) { date_parsed= as.POSIXct(date_str, format="%Y-%m-%d %H:%M:%S",tz="UTC") }
  if (is.na(date_parsed)) { date_parsed=as.POSIXct(date_str, format="%Y/%m/%d %H:%M",tz="UTC") }
  if (is.na(date_parsed)) { date_parsed=as.POSIXct(date_str, format="%Y/%m/%d/%H:%M",tz="UTC") }
  return(date_parsed)
}

df_SEP[['start_time']]=as.POSIXct(sapply(df_SEP[['>10.0 MeV 10.0 pfu SEP Start Time']],convert_datetime),format="%Y-%m-%d %H:%M:%S",tz="UTC")
df_SEP[['end_time']]=as.POSIXct(sapply(df_SEP[['>10.0 MeV 10.0 pfu SEP End Time']],convert_datetime),format="%Y-%m-%d %H:%M:%S",tz="UTC")
df_SEP[['Period_start_time']]=as.POSIXct(sapply(df_SEP[['Time Period Start']],convert_datetime),format="%Y-%m-%d %H:%M:%S",tz="UTC")
df_SEP[['Period_end_time']]=as.POSIXct(sapply(df_SEP[['Time Period End']],convert_datetime),format="%Y-%m-%d %H:%M:%S",tz="UTC")

df_SEP=df_SEP[!is.na(df_SEP$Period_start_time),]
df_SEP= df_SEP[order(df_SEP$Period_start_time),]


df_CME[['event_time']]=paste0(df_CME[['Date']], ' ',df_CME[['Time_only']])
df_CME[['event_time']]=as.POSIXct(sapply(df_CME[['event_time']], convert_datetime),format="%Y-%m-%d %H:%M:%S",tz="UTC")
df_CME=df_CME[order(df_CME$event_time), ]
df_CME=df_CME[!is.na(df_CME$donki_Latitude),]


df_flare[['start_time']]=as.POSIXct(sapply(df_flare[['start_time']], convert_datetime),format="%Y/%m/%d %H:%M:%S",tz="UTC")
df_flare[['peak_time']]=as.POSIXct(sapply(df_flare[['peak_time']], convert_datetime),format="%Y-%m-%d %H:%M:%S",tz="UTC")
df_flare[['end_time']]=as.POSIXct(sapply(df_flare[['end_time']], convert_datetime),format="%Y-%m-%d %H:%M:%S",tz="UTC")
df_flare2=df_flare2[,c('start_time','peak_time','end_time','label','ar_noaanum')]
df_flare2$event_date=NaN
names(df_flare2)=names(df_flare)
df_flare2[['start_time']]=as.POSIXct(sapply(df_flare2[['start_time']], convert_datetime),format="%Y/%m/%d %H:%M:%S",tz="UTC")
df_flare2[['peak_time']]=as.POSIXct(sapply(df_flare2[['peak_time']], convert_datetime),format="%Y/%m/%d %H:%M:%S",tz="UTC")
df_flare2[['end_time']]=as.POSIXct(sapply(df_flare2[['end_time']], convert_datetime),format="%Y/%m/%d %H:%M:%S",tz="UTC")
df_flare2=df_flare2[order(df_flare2$start_time),]
idx=which(df_flare2$start_time>max(df_flare$start_time))[1]
df_flare_all=rbind(df_flare,df_flare2[idx:nrow(df_flare2),])
df_flare_all[['duration_minutes']]=difftime(df_flare_all[['end_time']],df_flare_all[['start_time']], units = "mins") 
df_flare_all[['peak_duration_minutes']]=difftime( df_flare_all[['peak_time']],df_flare_all[['start_time']], units = "mins")  
error_ind=which(df_flare_all[['peak_duration_minutes']]<0)
# f_flare_all[error_ind,]
# Calculate the time of 00:00 on the second day of start_time and assign it to peak_time.
error_peak_time=as.POSIXct(format(df_flare_all[['start_time']][error_ind]+24*60*60, "%Y-%m-%d 00:00:00"),tz="UTC")
df_flare_all[['peak_time']][error_ind]=error_peak_time
df_flare_all[['peak_duration_minutes']][error_ind]=difftime( error_peak_time ,df_flare_all[['start_time']][error_ind], units = "mins") 
df_flare_all=df_flare_all[order(df_flare_all$start_time), ]


df_sharp[['sharp_time']] =as.POSIXct(sapply(df_sharp[['T_REC']], convert_datetime),format="%Y-%m-%d %H:%M:%S",tz="UTC")
df_sharp_temp=df_sharp[,!names(df_sharp) %in% c("UniqueID")]
df_sharp2_temp=df_sharp2[,!names(df_sharp2) %in% c("QUALITY")]

df_sharp_all=rbind(df_sharp_temp,df_sharp2_temp)
df_sharp_all=unique(df_sharp_all) 

library(multiUS)
non_impute_cols <- c('T_REC', 'sharp_time')
impute_cols <- setdiff(names(df_sharp_all), non_impute_cols)
df_numeric <- df_sharp_all[, impute_cols]
df_numeric[] <- lapply(df_numeric, as.numeric)
imputed_data <- KNNimp(df_numeric, k = 10, scale = TRUE, meth = "weighAvg")

df_sharp_all_imputed=df_sharp_all
df_sharp_all_imputed[,impute_cols]=imputed_data
summary(df_sharp_all_imputed)
summary(df_sharp_all)

                                  
write.csv(df_SEP,file = "/data/df_SEP.csv",row.names = FALSE)
write.csv(df_CME,file = "/data/df_CME.csv",row.names = FALSE)
write.csv(df_flare_all,file = "/data/df_flare.csv",row.names = FALSE)
write.csv(df_sharp_all,file = "/data/df_sharp.csv",row.names = FALSE)
write.csv(df_sharp_all_imputed,file = "/data/df_sharp_imputed.csv",row.names = FALSE)
####----------------------------------------------------------------------------


#####---------------------------------------------------------------------------
#  rolling_combinded.csv construction
####----------------------------------------------------------------------------
rm(list=ls())
library(lubridate)
library(dplyr)
library(data.table)
time_convert=function(timevec){
  timevec=ifelse(nchar(timevec)==10, paste0(timevec, " 00:00:00"), timevec)
  timevec=as.POSIXct(timevec,format="%Y-%m-%d %H:%M:%S",tz='UTC')
  return(timevec)
}
df_SEP_original=read.csv("/data_unprocessed/GOES_integral_PRIMARY.1986-02-03.2025-09-10_sep_events.csv",check.names = FALSE)
select_begin=as.POSIXct(min(time_convert(df_SEP_original$`Time Period Start`))-hours(24),tz="UTC")
select_end=as.POSIXct(min(max(time_convert(df_SEP_original$`Time Period End`)),max(df_CME0$event_time),max(df_flare0$end_time),max(df_sharp0$sharp_time)),tz="UTC")


df_CME0=read.csv("/data/df_CME.csv",check.names = FALSE)
df_CME0$event_time=time_convert(df_CME0$event_time)

df_flare0=read.csv("/data/df_flare.csv",check.names = FALSE)
df_flare0$start_time=time_convert(df_flare0$start_time)
df_flare0$peak_time=time_convert(df_flare0$peak_time)
df_flare0$end_time=time_convert(df_flare0$end_time)
ind=which(df_flare0$class=='SF')
df_flare0[ind,]$class='C5.8'  
# https://xras.ru/en/sun_flares.html?m=3&d=11&y=2025 for the flare data

df_sharp0=read.csv("data/df_sharp_imputed.csv",check.names = FALSE)
df_sharp0$sharp_time=time_convert(df_sharp0$sharp_time)


df_SEP0=read.csv("/data/df_SEP.csv",check.names = FALSE);dim(df_SEP0)
df_SEP0$start_time=time_convert(df_SEP0$start_time)
df_SEP0$end_time =time_convert( df_SEP0$end_time)
df_SEP0$Period_start_time=time_convert(df_SEP0$Period_start_time)
df_SEP0$Period_end_time =time_convert( df_SEP0$Period_end_time)

df_SEP=data.table(df_SEP0)[Period_start_time>=select_begin & Period_end_time <=select_end]
df_CME=data.table(df_CME0)[event_time>=select_begin & event_time <=select_end]
df_flare=data.table(df_flare0)[start_time>=select_begin & end_time<=select_end]
df_sharp=data.table(df_sharp0)[sharp_time>=select_begin & sharp_time<=select_end]


df_sharp_list=list()
years=c(years(select_begin):year(select_end))
for(yi in years){
  yi_begin=as.POSIXct(paste0(yi,'-01-01 00:00:00 UTC'),format="%Y-%m-%d %H:%M:%S",tz="UTC")
  yi_end=as.POSIXct(paste0(yi,'-12-31 23:59:59 UTC'),format="%Y-%m-%d %H:%M:%S",tz="UTC")
  df_sharp_list[[paste0('year',yi)]]=df_sharp[sharp_time>=yi_begin & sharp_time<=yi_end]
}


func_strength=function(class_i){
  Type=substr(class_i, 1, 1)
  Number=as.numeric(substr(class_i,2, nchar(class_i)))
  if (is.na(Number) || Number == 0) {
    Number = 1
  }
  ans=NaN
  if(Type=='A'){ans=Number*10^(-8)}
  if(Type=='B'){ans=Number*10^(-7)}
  if(Type=='C'){ans=Number*10^(-6)}
  if(Type=='M'){ans=Number*10^(-5)}
  if(Type=='X'){ans=Number*10^(-4)}
  return(ans)
}
flare_strength=sapply(df_flare[['class']], func_strength)
flare_strength_log=log(flare_strength)
df_flare[['strength']]=flare_strength
df_flare[['strength_log']]=flare_strength_log


features_flare=c("duration_minutes","peak_duration_minutes","strength_log")
features_sharp=c("LAT_MIN","LON_MIN","LAT_MAX","LON_MAX","USFLUX","MEANGAM","MEANGBT","MEANGBZ","MEANGBH",
                 "MEANJZD","TOTUSJZ","MEANALP","MEANJZH","TOTUSJH","ABSNJZH","SAVNCPP","MEANPOT","TOTPOT",
                 "MEANSHR","SHRGT45","SIZE","SIZE_ACR","NACR","NPIX")
features_CME=c("donki_Latitude","donki_Longitude","donki_HalfAngle","donki_Speed")

rolling_combinded=list();list_i=1

select_year=year(select_begin)
df_sharp=df_sharp_list[[paste0("year",select_year)]]
window_begin=select_begin
window_end=window_begin+hours(24)

while (window_end<select_end) {
  if(year(window_end)>select_year & year(window_begin)==select_year){
    df_sharp=rbind(df_sharp_list[[paste0("year",select_year)]],df_sharp_list[[paste0("year",year(window_end))]] )
  }
  if(year(window_end)>select_year & year(window_begin)>select_year){
    select_year=year(window_begin)
    print(paste0("select_year: ",select_year))
    df_sharp=df_sharp_list[[paste0("year",select_year)]]
  }
  
  candidates_sharp=df_sharp[sharp_time < window_end & sharp_time >= window_begin]
  candidates_CME=df_CME[event_time < window_end & event_time >= window_begin]
  future_CME=df_CME[event_time < (window_end+hours(24)) & event_time >= (window_begin+hours(24))]
  candidates_flare=df_flare[start_time < window_end & end_time >= window_begin]
  future_flare=df_flare[start_time < (window_end + hours(24)) & end_time >= (window_begin+hours(24))]
  candidates_SEP=df_SEP[period_start_time < window_end & period_end_time >= window_begin]
  future_SEP=df_SEP[period_start_time < (window_end+hours(24)) & period_end_time >= (window_begin+hours(24))]
  
  
  Matched=list()
  Matched[['window_begin']]=window_begin
  Matched[['window_end']]=window_end
  
  if(nrow(candidates_sharp)>0){
    Matched[['sharp_label']]=1
    for(ci in features_sharp){
      Matched[[paste0('sharp_',ci,'_min')]]=min(candidates_sharp[[ci]])
      Matched[[paste0('sharp_',ci,'_max')]]=max(candidates_sharp[[ci]])
      Matched[[paste0('sharp_',ci,'_avg')]]=mean(candidates_sharp[[ci]])
    }
  }else{
    Matched[['sharp_label']]=0
    for(ci in features_sharp){
      Matched[[paste0('sharp_',ci,'_min')]]=NaN
      Matched[[paste0('sharp_',ci,'_max')]]=NaN
      Matched[[paste0('sharp_',ci,'_avg')]]=NaN
    }
  }
  
  if(nrow(candidates_flare)>0){
    Matched[['flare_label']]=1
    Matched[['flare_num']]=nrow(candidates_flare)
    for(ci in features_flare){
      Matched[[paste0('flare_',ci,'_min')]]=min(na.omit(candidates_flare[[ci]]))
      Matched[[paste0('flare_',ci,'_max')]]=max(na.omit(candidates_flare[[ci]]))
      Matched[[paste0('flare_',ci,'_avg')]]=mean(na.omit(candidates_flare[[ci]]))
    }
  }else{
    Matched[['flare_label']]=0
    Matched[['flare_num']]=0
    for(ci in features_flare){
      # features_flare=c("duration_minutes","peak_duration_minutes","strength_log")
      if(ci=='stength_log'){
        Matched[[paste0('flare_',ci,'_min')]]=log(10^(-10))
        Matched[[paste0('flare_',ci,'_max')]]=log(10^(-10))
        Matched[[paste0('flare_',ci,'_avg')]]=log(10^(-10))
      }else{
        Matched[[paste0('flare_',ci,'_min')]]=0
        Matched[[paste0('flare_',ci,'_max')]]=0
        Matched[[paste0('flare_',ci,'_avg')]]=0
      }

    }
  }
  
  if(nrow(candidates_CME)>0){
    Matched[['CME_label']]=1
    Matched[['CME_num']]=nrow(candidates_CME)
    
    for(ci in features_CME){
      Matched[[paste0('CME_',ci,'_min')]]=min(na.omit(candidates_CME[[ci]]))
      Matched[[paste0('CME_',ci,'_max')]]=max(na.omit(candidates_CME[[ci]]))
      Matched[[paste0('CME_',ci,'_avg')]]=mean(na.omit(candidates_CME[[ci]]))
    }
  }else{
    Matched[['CME_label']]=0
    Matched[['CME_num']]=0 
    
    for(ci in features_CME){
      # features_CME=c("donki_Latitude","donki_Longitude","donki_HalfAngle","donki_Speed")
      if(ci %in% c("donki_HalfAngle","donki_Speed")){
        Matched[[paste0('CME_',ci,'_min')]]=0
        Matched[[paste0('CME_',ci,'_max')]]=0
        Matched[[paste0('CME_',ci,'_avg')]]=0 
      }else{
        Matched[[paste0('CME_',ci,'_min')]]=0
        Matched[[paste0('CME_',ci,'_max')]]=0
        Matched[[paste0('CME_',ci,'_avg')]]=0
      }
    }
  }
  
  if(nrow(future_flare)>0){
    Matched[['future_flare_label']]=1
    Matched[['future_flare_num']]=nrow(future_flare)
    for(ci in features_flare){
      Matched[[paste0('future_flare_',ci,'_min')]]=min(na.omit(future_flare[[ci]]))
      Matched[[paste0('future_flare_',ci,'_max')]]=max(na.omit(future_flare[[ci]]))
      Matched[[paste0('future_flare_',ci,'_avg')]]=mean(na.omit(future_flare[[ci]]))
    }
  }else{
    Matched[['future_flare_label']]=0
    Matched[['future_flare_num']]=0
    for(ci in features_flare){
      # features_flare=c("duration_minutes","peak_duration_minutes","strength_log")
      if(ci=='stength_log'){
        Matched[[paste0('future_flare_',ci,'_min')]]=log(10^(-10))
        Matched[[paste0('future_flare_',ci,'_max')]]=log(10^(-10))
        Matched[[paste0('future_flare_',ci,'_avg')]]=log(10^(-10))
      }else{
        Matched[[paste0('future_flare_',ci,'_min')]]=0
        Matched[[paste0('future_flare_',ci,'_max')]]=0
        Matched[[paste0('future_flare_',ci,'_avg')]]=0
      }
    }
  }
  if(nrow(future_CME)>0){
    Matched[['future_CME_label']]=1
    Matched[['future_CME_num']]=nrow(future_CME)
    for(ci in features_CME){
      Matched[[paste0('future_CME_',ci,'_min')]]=min(na.omit(future_CME[[ci]]))
      Matched[[paste0('future_CME_',ci,'_max')]]=max(na.omit(future_CME[[ci]]))
      Matched[[paste0('future_CME_',ci,'_avg')]]=mean(na.omit(future_CME[[ci]]))
    }
  }else{
    Matched[['future_CME_label']]=0
    Matched[['future_CME_num']]=0
    for(ci in features_CME){
      # features_CME=c("donki_Latitude","donki_Longitude","donki_HalfAngle","donki_Speed")
      if(ci %in% c("donki_HalfAngle","donki_Speed")){
        Matched[[paste0('future_CME_',ci,'_min')]]=0
        Matched[[paste0('future_CME_',ci,'_max')]]=0
        Matched[[paste0('future_CME_',ci,'_avg')]]=0 
      }else{
        Matched[[paste0('future_CME_',ci,'_min')]]=0
        Matched[[paste0('future_CME_',ci,'_max')]]=0
        Matched[[paste0('future_CME_',ci,'_avg')]]=0
      }
    }
  }
  
  if(nrow(future_SEP)>0){ 
    if(length(na.omit(future_SEP$start_time))>0){
      Matched[['future_Operational_SEP_label']]=1
    }else{
      Matched[['future_Operational_SEP_label']]=0
    }
    Matched[['future_SEP_MaxFlux']]=max(na.omit(future_SEP$`>10.0 MeV 10.0 pfu Max Flux (pfu)`))
    Matched[['future_SEP_label']]=1
    
  }else{ 
    Matched[['future_Operational_SEP_label']]=0
    Matched[['future_SEP_MaxFlux']]=0
    Matched[['future_SEP_label']]=0
  }
  
  
  Matched=data.frame(Matched)
  rolling_combinded[[list_i]]=data.frame(Matched)
  list_i=list_i+1
  
  window_begin=window_begin+hours(24)
  window_end=window_begin+hours(24)
}
rolling_combinded=data.frame(rbindlist(rolling_combinded, fill=TRUE))
write.csv(rolling_combinded,file = "/data/rolling_combinded.csv",row.names = FALSE)
#####---------------------------------------------------------------------------




#####---------------------------------------------------------------------------
#  rolling_combinded_testing.csv  and _training.csv construction
####----------------------------------------------------------------------------
rm(list=ls())
library(lubridate)
library(dplyr)
library(data.table)
rolling_combinded=read.csv("/data/rolling_combinded.csv")
rolling_combinded$window_begin=as.POSIXct(rolling_combinded$window_begin,tz='UTC')
rolling_combinded$window_end=as.POSIXct(rolling_combinded$window_end,tz='UTC')


SEPVAL=list()
SEPevents=read.csv('/data/SEPValidationChallengePhaseIII_SEPevents_v5.csv',check.names = FALSE)
SEPevents$start_time=SEPevents$`Event Period Start Time for Continuous Forecast Models (24 hours prior to start)`
SEPevents=SEPevents[nchar(SEPevents$start_time)>0,]
SEPevents$start_time=as.POSIXct(SEPevents$start_time,tz='UTC')
SEPevents=SEPevents[order(SEPevents$start_time), ]

NonSEPevent=read.csv('/data/SEPValidationChallengePhaseIII_NonEvents_v4.csv',check.names = FALSE)
NonSEPevent$start_time=NonSEPevent$`Event Period Start Time for Continuous Forecast Models (24 hours prior to flare)`
NonSEPevent=NonSEPevent[nchar(NonSEPevent$start_time)>0,]
NonSEPevent$start_time=as.POSIXct(NonSEPevent$start_time,tz='UTC')
NonSEPevent=NonSEPevent[order(NonSEPevent$start_time), ]

SEPVAL$SEPevents=unique(SEPevents$start_time+hours(24))
SEPVAL$NonSEPevent=unique(NonSEPevent$start_time+hours(24))


Testing_SEP_rows=c()
for(i in 1:length(SEPVAL$SEPevents)){
  time_i=SEPVAL$SEPevents[i]-hours(24)
  win_i=which(rolling_combinded$window_begin<= time_i & rolling_combinded$window_end > time_i)
  Testing_SEP_rows=c(Testing_SEP_rows,win_i)
}
Testing_windows_SEP=rolling_combinded[Testing_SEP_rows,]
Testing_windows_SEP$future_SEP_label=1
Testing_windows_SEP$future_Operational_SEP_label=1

Testing_NonSEP_rows=c()
for(i in 1:length(SEPVAL$NonSEPevent)){
  time_i=SEPVAL$NonSEPevent[i]-hours(24)
  win_i=which(rolling_combinded$window_begin<= time_i & rolling_combinded$window_end > time_i)
  Testing_NonSEP_rows=c(Testing_NonSEP_rows,win_i)
}
Testing_windows_NonSEP=rolling_combinded[Testing_NonSEP_rows,]
Testing_windows_NonSEP$future_SEP_label=0
Testing_windows_NonSEP$future_Operational_SEP_label=0

rolling_combinded_testing=rbind(Testing_windows_SEP,Testing_windows_NonSEP)
rolling_combinded_testing$sharp_label=1
rolling_combinded_testing$flare_label=1
rolling_combinded_testing$CME_label=1

rolling_combinded_training=rolling_combinded[-c(Testing_SEP_rows,Testing_NonSEP_rows),]

write.csv(rolling_combinded_training,file = "/data/rolling_combinded_training.csv",row.names = FALSE)
write.csv(rolling_combinded_testing,file = "/data/rolling_combinded_testing.csv",row.names = FALSE)





