rm(list=ls())
df_CME_new=read.table("/data_unprocessed/CMEAnalysis.txt", quote="\"", comment.char="")
# https://kauai.ccmc.gsfc.nasa.gov/DONKI/search/
library(dplyr)
library(lubridate)

df_CME_new <- df_CME_new %>%
  mutate(
    V2 = as.numeric(sub("lat=", "", V2)),         # Remove 'lat=' from V2
    V3 = as.numeric(sub("lon=", "", V3)),         # Remove 'lat=' from V2
    V4 = as.numeric(sub("rad=", "", V4)), # Remove 'rad=' from V4 and convert to numeric
    V5 = as.numeric(sub("vel=", "", V5)), # Remove 'rad=' from V4 and convert to numeric
    Date = format(ymd_hm(V1), "%Y/%m/%d"),   # Extract date as yyyy/mm/dd from V1
    Time = format(ymd_hm(V1), "%H:%M:%S")    # Extract time as hh:mm:ss from V1
  )

head(df_CME_new)
names(df_CME_new)=c('donki_Time','donki_Latitude','donki_Longitude','donki_HalfAngle','donki_Speed',
             'donki_AssociatedCMEID','donki_Catalog','donki_Prime','donki_MeasurementType','Date','Time_only')


df_sharp_new=read.csv("/data_unprocessed/sharps_20250901_20251115.csv",check.names = FALSE)
df_sharp_new=unique(df_sharp_new)

df_flare_new1=read.csv("/data_unprocessed/sunpy_go16_250901_251110.csv",check.names = FALSE)
df_flare_new2=read.csv("/data_unprocessed/sunpy_go16_251001_251115.csv",check.names = FALSE)
df_flare_new=rbind(data.frame(df_flare_new1),data.frame(df_flare_new2))
df_flare_new=unique(df_flare_new)

df_sharp=read.csv("/data_unprocessed/clean_SHARP_20100501_20240224.csv",check.names = FALSE)
df_CME=read.csv("/data_unprocessed/CME_list_merged.csv",check.names = FALSE);
df_CME=df_CME[which(!is.na(df_CME$donki_Latitude)),]
df_flare=read.csv("/data_unprocessed/GoesFlareList-75-24.csv",check.names = FALSE)
df_SEP=read.csv("/data_unprocessed/GOES_integral_PRIMARY.1986-02-03.2025-09-10_sep_events.csv",check.names = FALSE)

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

df_CME_new[['event_time']]=paste0(df_CME_new[['Date']], ' ',df_CME_new[['Time_only']])
df_CME_new[['event_time']]=as.POSIXct(sapply(df_CME_new[['event_time']], convert_datetime),format="%Y/%m/%d %H:%M:%S",tz="UTC")

df_flare_new=df_flare_new[,c('start_time','peak_time','end_time','label','ar_noaanum')]
df_flare_new$event_date=NaN
names(df_flare_new)=names(df_flare)
df_flare_new[['start_time']]=as.POSIXct(sapply(df_flare_new[['start_time']], convert_datetime),format="%Y/%m/%d %H:%M:%S",tz="UTC")
df_flare_new[['peak_time']]=as.POSIXct(sapply(df_flare_new[['peak_time']], convert_datetime),format="%Y/%m/%d %H:%M:%S",tz="UTC")
df_flare_new[['end_time']]=as.POSIXct(sapply(df_flare_new[['end_time']], convert_datetime),format="%Y/%m/%d %H:%M:%S",tz="UTC")
df_flare_new=df_flare_new[order(df_flare_new$start_time),]
df_flare_new[['duration_minutes']]=difftime(df_flare_new[['end_time']],df_flare_new[['start_time']], units = "mins") 
df_flare_new[['peak_duration_minutes']]=difftime( df_flare_new[['peak_time']],df_flare_new[['start_time']], units = "mins")  


time_vec_clean=gsub("_", " ", sub("_TAI$", "", df_sharp_new$T_REC))
time_vec_posix=as.POSIXct(time_vec_clean, format="%Y.%m.%d %H:%M:%S",tz="UTC")
time_vec_formatted=as.POSIXct(format(time_vec_posix, "%Y/%m/%d %H:%M:%S"),format="%Y/%m/%d %H:%M:%S",tz="UTC")
df_sharp_new$sharp_time=time_vec_formatted
df_sharp_new=df_sharp_new[order(df_sharp_new$sharp_time), ]

df_SEP[['start_time']]=as.POSIXct(sapply(df_SEP[['Time Period Start']],convert_datetime),format="%Y-%m-%d %H:%M:%S",tz="UTC")
df_SEP[['end_time']]=as.POSIXct(sapply(df_SEP[['Time Period End']],convert_datetime),format="%Y-%m-%d %H:%M:%S",tz="UTC")

select_time_begin=max(df_SEP$`end_time`)+hours(24)
select_time_end=max(df_sharp_new$sharp_time)

df_CME_new=df_CME_new[which(df_CME_new$event_time >=select_time_begin & df_CME_new$event_time <=select_time_end),]
df_CME_new=df_CME_new[order(df_CME_new$event_time), ]
df_flare_new=df_flare_new[which(df_flare_new$start_time>=select_time_begin & df_flare_new$end_time<=select_time_end),]
df_flare_new=df_flare_new[order(df_flare_new$start_time), ]
df_sharp_new=df_sharp_new[which(df_sharp_new$sharp_time >=select_time_begin & df_sharp_new$sharp_time <=select_time_end),]
df_sharp_new=df_sharp_new[order(df_sharp_new$sharp_time), ]


write.csv(df_CME_new,file = "/data_nrt/df_CME_new.csv",row.names = FALSE)
write.csv(df_flare_new,file = "/data_nrt/df_flare_new.csv",row.names = FALSE)
write.csv(df_sharp_new,file = "/data_nrt/df_sharp_new.csv",row.names = FALSE)
####----------------------------------------------------------------------------


#####---------------------------------------------------------------------------
#  rolling_combinded_new.csv construction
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

df_CME0=read.csv("/data_nrt/df_CME_new.csv",check.names = FALSE)
df_CME0$event_time=time_convert(df_CME0$event_time)
df_flare0=read.csv("/data_nrt/df_flare_new.csv",check.names = FALSE)
df_flare0$start_time=time_convert(df_flare0$start_time)
df_flare0$peak_time=time_convert(df_flare0$peak_time)
df_flare0$end_time=time_convert(df_flare0$end_time)

df_sharp0=read.csv("/data_nrt/df_sharp_new.csv",check.names = FALSE)
df_sharp0$sharp_time=time_convert(df_sharp0$sharp_time)
df_sharp0=df_sharp0[!is.na(df_sharp0$MEANGAM) & !is.na(df_sharp0$MEANSHR),]


select_begin=min(df_sharp0$sharp_time)
select_end=max(df_sharp0$sharp_time)

df_CME=data.table(df_CME0)
df_flare=data.table(df_flare0)
df_sharp=data.table(df_sharp0)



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

window_begin=select_begin
window_end=window_begin+hours(24)

while (window_end<select_end) {
  
  candidates_sharp=df_sharp[sharp_time < window_end & sharp_time >= window_begin]
  candidates_CME=df_CME[event_time < window_end & event_time >= window_begin]
  future_CME=df_CME[event_time < (window_end+hours(24)) & event_time >= (window_begin+hours(24))]
  candidates_flare=df_flare[start_time < window_end & end_time >= window_begin]
  future_flare=df_flare[start_time<(window_end + hours(24)) & end_time >= (window_begin+hours(24))]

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
        Matched[[paste0('CME_',ci,'_min')]]=NaN
        Matched[[paste0('CME_',ci,'_max')]]=NaN
        Matched[[paste0('CME_',ci,'_avg')]]=NaN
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
        Matched[[paste0('future_CME_',ci,'_min')]]=NaN
        Matched[[paste0('future_CME_',ci,'_max')]]=NaN
        Matched[[paste0('future_CME_',ci,'_avg')]]=NaN
      }
    }
  }

  Matched[['future_SEP_MaxFlux']]=NaN
  Matched[['future_SEP_label']]=NaN

  
  
  Matched=data.frame(Matched)
  rolling_combinded[[list_i]]=data.frame(Matched)
  list_i=list_i+1
  
  window_begin=window_begin+hours(24)
  window_end=window_begin+hours(24)
}

rolling_combinded=data.frame(rbindlist(rolling_combinded, fill=TRUE))
write.csv(rolling_combinded,file = "/data_nrt/rolling_combinded_new.csv",row.names = FALSE)



